#!/usr/bin/env python
"""Build the offline, single-file HTML tools for the human labels of the 80 real notes.

Three files (decision D30):

  annotation_tool/ConsultTrace_blind_check.html    FOR RATERS. Blind mode only, the 10 blind-check notes (real_dev).
                                                   Label-free: no silver, A/B, adjudication or gold-set data, no silver
                                                   reveal, no bulk actions. Its exports are the human-agreement check
                                                   and the gold labels of those 10 notes.
  annotation_tool/ConsultTrace_gold_tool.html      FOR RATERS. Gold (blind) mode only: the gold set of the other notes
                                                   (phase 1: the 10 other real_dev notes; phase 2: + the 60 real_test
                                                   notes). Label-free; gold-set membership is a bare flag, rule letters
                                                   are never embedded; no bulk actions.
  annotation_tool/ConsultTrace_maintainer_NOT_FOR_RATERS.html
                                                   NOT FOR RATERS. Review, Blind and Gold (blind) modes with the
                                                   silver, A and B labels and adjudicator rationales. Exports from it
                                                   are refused as gold input.

Every build leaves the real_test notes out completely unless --unlock-test-notes is given, which requires
--systems-freeze MANIFEST (consulttrace.real.systems_freeze, written once every final system is frozen); the manifest's
SHA-256 goes into META and so into every export. The gold set, the blind subset and the double sample come from
consulttrace.real.finalize_labels (one definition for the tools, the merge and the agreement report); rule (e) reads the
real_dev predictions of --dev-systems (default: every v1 seed of the registered systems) and, when unlocked, the real_test
predictions of the frozen systems; a listed system without predictions stops the build (never skipped).

Reads
  data/real/real80.jsonl                                 80 notes (id, sample_name, specialty, split, text, ...)
  data/real/real80_statements.jsonl                      current segmentation (seg_v3: 4,592 statements)
  data/real/labels/real80_silver.jsonl                   silver labels on the current segmentation (maintainer file;
                                                         gold-set rules c/d). If missing, annotator A is a TEMPORARY
                                                         pre-annotation.
  data/real/annotation/{A,B}/batch_*.jsonl               the two LLM annotators (segmentation v1, joined through
                                                         segv1_statement_id)
  data/real/annotation/adjudicated/*.jsonl               adjudicator rationales (maintainer file only)
  results/predictions/<system>/real_dev.jsonl            rule (e) flags (--dev-systems)
  docs/annotation_guidelines.md                          quick-reference panel (sections 1-8), in every file

Progress saved in the browser is keyed by statement id (separately per file kind), so labels survive a rebuild.

Usage:
  .venv/bin/python scripts/build_annotation_tool.py [--build all|blind-check|gold|maintainer] [--out-dir DIR]
      [--dev-systems DIR ...] [--unlock-test-notes --systems-freeze results/final_freeze_manifest.json]
"""
from __future__ import annotations

import argparse
import collections
import hashlib
import html
import json
import re
import sys
from datetime import datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))
from consulttrace.real import systems_freeze as sfz  # noqa: E402
from consulttrace.real.finalize_labels import (BLIND_SUBSET_SIZE, DEV_SYSTEMS, PLAN_SECTION,  # noqa: E402
                                               blind_subset, double_sample, gold_set, gold_set_version,
                                               gold_set_versions, parse_gap, rule_contributions, system_flags)

REAL = ROOT / "data" / "real"
ANN = REAL / "annotation"
NOTES_FILE = REAL / "real80.jsonl"
STMT_FILE = REAL / "real80_statements.jsonl"
SILVER_FILE = REAL / "labels" / "real80_silver.jsonl"
ADJ_FILE = ANN / "adjudicated" / "adjudications.jsonl"
RESEG_ADJ_FILE = ANN / "adjudicated" / "resegment_adjudications.jsonl"
GUIDE_FILE = ROOT / "docs" / "annotation_guidelines.md"
OUT_DIR = ROOT / "annotation_tool"
BUILD_FILES = {"blind-check": "ConsultTrace_blind_check.html", "gold": "ConsultTrace_gold_tool.html",
               "maintainer": "ConsultTrace_maintainer_NOT_FOR_RATERS.html"}
OLD_FILES = ("ConsultTrace_annotation_tool.html",)  # the pre-C-01 tool: labels under a rater-facing name
BUILD_MODES = {"blind-check": ["blind"], "gold": ["gold_blind"], "maintainer": ["review", "blind", "gold_blind"]}
BUILD_STORAGE = {"blind-check": "consulttrace.blindcheck.v1", "gold": "consulttrace.gold.v1",
                 "maintainer": "consulttrace.annotation.v1"}
# the only keys a rater file may embed (no silver, A/B, adjudication or label-derived field)
RATER_STMT_KEYS = ("id", "n", "x", "s", "e", "sec", "g", "p", "mk", "rs", "gs")
RATER_NOTE_KEYS = ("id", "name", "spec", "grp", "split", "num", "text", "rows", "i0", "k", "bs", "ds")
RATER_META_KEYS = ("tool_version", "built_at", "data_version", "segmenter", "n_notes", "n_statements", "names", "build",
                   "label_free", "modes", "storage", "blind_subset", "double_sample", "gold_set_size",
                   "gold_set_by_split", "gold_set_version", "gold_set_versions", "test_notes_locked",
                   "n_test_notes_withheld", "systems_freeze_sha256", "systems_freeze_created_at", "guidelines",
                   "guidelines_version")
# JSON fragments that only label data produce; none may occur in a rater file
LABEL_MARKERS = ('"sv":', '"a":{', '"b":{', '"ab":', '"rl":', '"ap":', '"ndis":', '"src":', '"why":', '"l":"CRITICAL"',
                 '"l":"OTHER"', '"l":"HISTORY"', '"l":"INPATIENT_PLAN"', '"st":"MED_START"', '"silver_counts"',
                 '"source_counts"', '"silver_desc"', '"gold_rules"', '"rules":{"a"')

TOOL_VERSION = "1.4"
LABELS = ["CRITICAL", "HISTORY", "RULED_OUT", "DONE_INPATIENT", "INPATIENT_PLAN", "OTHER"]
SUBTYPES = ["MED_START", "MED_CHANGE", "FOLLOW_UP_TEST", "FOLLOW_UP_VISIT", "MONITORING", "RESTRICTION"]
LABEL_CLASS = {"CRITICAL": "crit", "HISTORY": "hist", "RULED_OUT": "ro", "DONE_INPATIENT": "done",
               "INPATIENT_PLAN": "plan", "OTHER": "oth"}
PLAIN = {"OTHER", "HISTORY"}
TEAM = ["Danit Shifman Abukasis", "David Levin"]
# statements in these sections always pass the "decision-relevant only" filter (= gold-set rule a)
REL_SECTION = PLAN_SECTION
GUIDE_OPEN = {"3", "4", "7", "8"}  # guideline sections expanded by default
MAX_BYTES = 4 * 1024 * 1024


# ----------------------------------------------------------------------------------------------------------------
# data
# ----------------------------------------------------------------------------------------------------------------
def read_jsonl(path: Path) -> list[dict]:
    with open(path, encoding="utf-8") as fh:
        return [json.loads(line) for line in fh if line.strip()]


def load_annotator(who: str) -> dict[str, dict]:
    out: dict[str, dict] = {}
    for p in sorted((ANN / who).glob("batch_*.jsonl")):
        for r in read_jsonl(p):
            out[r["statement_id"]] = r
    return out


def compact(r: dict | None, keep_comment: bool = True) -> dict | None:
    """{label, subtype, uncertain, comment} -> {l, st?, u?, c?}; None when the label is missing/invalid."""
    if not r or r.get("label") not in LABELS:
        return None
    out: dict = {"l": r["label"]}
    if r["label"] == "CRITICAL" and r.get("subtype") in SUBTYPES:
        out["st"] = r["subtype"]
    if r.get("uncertain") is True:
        out["u"] = 1
    comment = str(r.get("comment") or "").strip()
    if keep_comment and comment:
        out["c"] = comment
    return out


def disagree(a: dict | None, b: dict | None) -> bool:
    if not a or not b:
        return False
    return a["l"] != b["l"] or (a["l"] == "CRITICAL" and a.get("st") != b.get("st"))


def first_text(r: dict, keys: tuple[str, ...]) -> str:
    return next((str(r[k]).strip() for k in keys if r.get(k) and str(r[k]).strip()), "")


def ab_id(s: dict) -> str:
    """Id of the statement annotators A/B (and the first adjudication) saw: they labelled segmentation v1."""
    return s.get("segv1_statement_id") or s["statement_id"]


def load_rationales(path: Path) -> dict[str, str]:
    if not path.exists():
        return {}
    out = {}
    for r in read_jsonl(path):
        t = first_text(r, ("rationale", "comment", "reason", "justification"))
        if t:
            out[r["statement_id"]] = t
    return out


def load_silver(path: Path, stmts: list[dict], A: dict) -> tuple[dict, str, str, list[str]]:
    """Return ({statement_id: {l, st?, u?, src, r?, why?}}, source, description, warnings)."""
    warnings: list[str] = []
    why_v1 = load_rationales(ADJ_FILE)          # keyed by segmentation-v1 ids
    why_reseg = load_rationales(RESEG_ADJ_FILE)  # keyed by current ids
    parts = collections.Counter(ab_id(s) for s in stmts)
    sv: dict[str, dict] = {}
    if path.exists():
        rows = {r["statement_id"]: r for r in read_jsonl(path)}
        fallback = []
        for s in stmts:
            sid = s["statement_id"]
            r = rows.get(sid)
            rec = compact(r, keep_comment=False)
            if rec is None:
                rec = compact(A.get(ab_id(s)), keep_comment=False) or {"l": "OTHER"}
                rec["src"] = "fallback-A"
                fallback.append(sid)
            else:
                rec["src"] = str(r.get("source") or "silver")
                if r.get("rule"):
                    rec["r"] = str(r["rule"])
                w = first_text(r, ("rationale", "comment"))
                if not w and rec["src"] == "adjudicated" and parts[ab_id(s)] == 1:
                    w = why_v1.get(ab_id(s), "")
                if not w and rec["src"] == "resegment-adjudicated":
                    w = why_reseg.get(sid, "")
                if w:
                    rec["why"] = w
            sv[sid] = rec
        extra = len(set(rows) - set(sv))
        if fallback:
            warnings.append(f"{len(fallback)} statements missing/invalid in {path.name} -> annotator A used, "
                            f"e.g. {fallback[:3]}")
        if extra:
            warnings.append(f"{extra} statement ids in {path.name} are not in real80_statements.jsonl (ignored)")
        src = collections.Counter(v["src"] for v in sv.values())
        desc = ", ".join(f"{n:,} {k}" for k, n in src.most_common())
        return sv, "silver", f"silver labels from {path.relative_to(ROOT) if path.is_relative_to(ROOT) else path} " \
                             f"({desc})", warnings
    for s in stmts:
        rec = compact(A.get(ab_id(s)), keep_comment=False) or {"l": "OTHER"}
        rec["src"] = "temp-A"
        sv[s["statement_id"]] = rec
    warnings.append(f"{path} not found -> TEMPORARY pre-annotation from annotator A. Re-run this script once it exists.")
    return sv, "temporary-A", ("annotator A only (data/real/labels/real80_silver.jsonl did not exist when this file "
                               "was built)"), warnings


def pick_blind_subset(notes: list[dict], k: int) -> list[str]:
    """Blind-check subset (same notes for both annotators): k real_dev notes only, stratified by specialty group, in
    the order of sha1("consulttrace-blind:<id>") (finalize_labels.blind_subset). No real_test note is opened."""
    return blind_subset(notes, k)


def raw_label(rec: dict | None) -> dict | None:
    """Compact {l, st?, u?} -> {label, subtype, uncertain} (the record shape finalize_labels.gold_set reads)."""
    if not rec or not rec.get("l"):
        return None
    return {"label": rec["l"], "subtype": rec.get("st"), "uncertain": bool(rec.get("u"))}


def build_records(notes, stmts, sv, A, B, blind_ids, gold_ids=frozenset(), double_ids=frozenset(), num_of=None):
    """Embedded notes and statements. Gold-set membership is a bare flag (gs: 1): no label, no rule. num_of: the
    note's number among all 80 notes (shown, and used for the odd / even shares)."""
    by_note = collections.defaultdict(list)
    for s in stmts:
        by_note[s["note_id"]].append(s)
    parts = collections.Counter(ab_id(s) for s in stmts)
    out_notes, out_st = [], []
    for n_idx, note in enumerate(notes):
        text = note["text"]
        rows: list = []
        prev, group, ndis, i0 = 0, 0, 0, len(out_st)
        for s in sorted(by_note[note["id"]], key=lambda r: r["start"]):
            gap = text[prev:s["start"]]
            gap_rows, marker = parse_gap(gap)
            for r in gap_rows:
                rows.append(r)
                group += r[0] == "h"
            sid, v1 = s["statement_id"], ab_id(s)
            a, b, silver = compact(A.get(v1)), compact(B.get(v1)), sv[sid]
            sec = s.get("section") or ""
            rec = {"id": sid, "n": n_idx, "x": s["idx"], "s": s["start"], "e": s["end"], "sec": sec, "g": group}
            if prev == 0 or "\n" in gap:
                rec["p"] = 1
            if marker:
                rec["mk"] = marker
            if parts[v1] > 1:
                rec["ap"] = v1  # A/B labelled the whole statement before re-segmentation split it
            ab = disagree(a, b)
            pre = [x for x in (silver, a, b) if x]
            if REL_SECTION.search(sec):
                rec["rs"] = 1
            if ab or any(x["l"] not in PLAIN or x.get("u") for x in pre):
                rec["rl"] = 1
            if ab:
                rec["ab"] = 1
                ndis += 1
            if sid in gold_ids:
                rec["gs"] = 1
            rec["sv"] = silver
            rec["a"] = a or {"l": None}
            rec["b"] = b or {"l": None}
            rows.append(len(out_st))
            out_st.append(rec)
            prev = s["end"]
        tail, _ = parse_gap(text[prev:])
        rows.extend(tail)
        out_notes.append({"id": note["id"], "name": note.get("sample_name") or note["id"],
                          "spec": note.get("specialty", ""), "grp": note.get("specialty_group", ""),
                          "split": note.get("split", ""), "num": (num_of or {}).get(note["id"], n_idx + 1),
                          "text": text, "rows": rows, "i0": i0,
                          "k": len(out_st) - i0, "ndis": ndis, "bs": int(note["id"] in blind_ids),
                          "ds": int(note["id"] in double_ids)})
    return out_notes, out_st


# ----------------------------------------------------------------------------------------------------------------
# guidelines (Markdown subset -> HTML)
# ----------------------------------------------------------------------------------------------------------------
def md_inline(s: str) -> str:
    s = html.escape(s, quote=False)
    codes: list[str] = []

    def stash(m: re.Match) -> str:
        codes.append(m.group(1))
        return f"\x00{len(codes) - 1}\x00"

    s = re.sub(r"`([^`]+)`", stash, s)
    s = re.sub(r"\*\*(.+?)\*\*", r"<strong>\1</strong>", s)
    s = re.sub(r"(?<![\w*])\*(?=\S)(.+?)(?<=\S)\*(?![\w*])", r"<em>\1</em>", s)

    def unstash(m: re.Match) -> str:
        c = codes[int(m.group(1))]
        if c in LABEL_CLASS:
            return f'<code class="chip f-{LABEL_CLASS[c]}">{c}</code>'
        if c in SUBTYPES:
            return f'<code class="subc">{c}</code>'
        return f"<code>{c}</code>"

    return re.sub(r"\x00(\d+)\x00", unstash, s)


def md_plain(s: str) -> str:
    s = re.sub(r"`([^`]+)`", r"\1", s)
    s = re.sub(r"\*\*(.+?)\*\*", r"\1", s)
    s = re.sub(r"(?<![\w*])\*(?=\S)(.+?)(?<=\S)\*(?![\w*])", r"\1", s)
    return re.sub(r"\s+", " ", s).strip()


def md_table(rows: list[str], rules: dict) -> str:
    cells = [[c.strip() for c in r.strip().strip("|").split("|")] for r in rows]
    cells = [r for r in cells if not all(re.fullmatch(r":?-{3,}:?", c) for c in r if c)]
    head, body = cells[0], cells[1:]
    trs = []
    for r in body:
        rid = ""
        if r and re.fullmatch(r"A\d{1,2}", r[0]):
            rid = f' id="g-{r[0]}"'
            rules[r[0]] = f"{r[0]}: " + " → ".join(md_plain(c) for c in r[1:])
        trs.append(f"<tr{rid}>" + "".join(f"<td>{md_inline(c)}</td>" for c in r) + "</tr>")
    th = "".join(f"<th>{md_inline(c)}</th>" for c in head)
    return f'<div class="tw"><table><thead><tr>{th}</tr></thead><tbody>{"".join(trs)}</tbody></table></div>'


def md_blocks(lines: list[str], num: str, rules: dict) -> str:
    out: list[str] = []
    block_start = re.compile(r"^(#{1,6}\s|\s*\||\d+\.\s|[*-]\s|>)")
    i = 0
    while i < len(lines):
        line = lines[i]
        if not line.strip():
            i += 1
            continue
        m = re.match(r"^#{3,6}\s+(?:(\d+(?:\.\d+)+)\s+)?(.*)$", line)
        if m:
            sub, title = m.group(1), m.group(2)
            if sub:
                rules[f"sec{sub}"] = f"§{sub} {md_plain(title)}"
            anchor = f' id="g-sec{sub.replace(".", "-")}"' if sub else ""
            out.append(f"<h4{anchor}>{(sub + ' ') if sub else ''}{md_inline(title)}</h4>")
            i += 1
            continue
        if line.lstrip().startswith("|"):
            rows = []
            while i < len(lines) and lines[i].lstrip().startswith("|"):
                rows.append(lines[i])
                i += 1
            out.append(md_table(rows, rules))
            continue
        if re.match(r"^\d+\.\s", line):
            items: list[list[str]] = []
            while i < len(lines) and re.match(r"^\d+\.\s", lines[i]):
                mm = re.match(r"^(\d+)\.\s+(.*)$", lines[i])
                items.append([mm.group(1), mm.group(2).strip()])
                i += 1
                while i < len(lines) and lines[i].startswith("   ") and lines[i].strip():
                    items[-1][1] += " " + lines[i].strip()
                    i += 1
            lis = []
            for n, t in items:
                rules[f"sec{num}.{n}"] = f"§{num}.{n} {md_plain(t)}"
                lis.append(f'<li id="g-sec{num}-{n}" value="{n}">{md_inline(t)}</li>')
            out.append("<ol>" + "".join(lis) + "</ol>")
            continue
        if re.match(r"^[*-]\s", line):
            items2: list[str] = []
            while i < len(lines) and re.match(r"^[*-]\s", lines[i]):
                items2.append(lines[i][2:].strip())
                i += 1
                while i < len(lines) and lines[i].startswith("  ") and lines[i].strip() \
                        and not re.match(r"^\s*[*-]\s", lines[i]):
                    items2[-1] += " " + lines[i].strip()
                    i += 1
            out.append("<ul>" + "".join(f"<li>{md_inline(t)}</li>" for t in items2) + "</ul>")
            continue
        if line.startswith(">"):
            q = []
            while i < len(lines) and lines[i].startswith(">"):
                q.append(lines[i][1:].strip())
                i += 1
            out.append(f"<blockquote>{md_inline(' '.join(q))}</blockquote>")
            continue
        para = []
        while i < len(lines) and lines[i].strip() and not block_start.match(lines[i]):
            para.append(lines[i].strip())
            i += 1
        if not para:
            para.append(line.strip())
            i += 1
        out.append(f"<p>{md_inline(' '.join(para))}</p>")
    return "\n".join(out)


def guide_version(md: str) -> str:
    """Latest version named in the guideline headings, e.g. 'v1.2' (the title line may still say v1.0)."""
    found = re.findall(r"\bv(\d+)\.(\d+)\b", "\n".join(l for l in md.splitlines() if l.startswith("#")))
    return "v{}.{}".format(*max((int(a), int(b)) for a, b in found)) if found else ""


def build_guide(md: str) -> tuple[str, dict, str]:
    lines = md.splitlines()
    title = next((l[2:].strip() for l in lines if l.startswith("# ")), "Annotation guidelines")
    sections: list[list] = []
    current = None
    for line in lines:
        m = re.match(r"^##\s+(\d+)\.\s+(.*)$", line)
        if m:
            current = [m.group(1), m.group(2).strip(), []]
            sections.append(current)
        elif line.startswith("## ") or line.startswith("# "):
            current = None
        elif current is not None:
            current[2].append(line)
    rules: dict[str, str] = {}
    parts = []
    for num, stitle, body in sections:
        rules[f"sec{num}"] = f"§{num} {md_plain(stitle)}"
        parts.append(f'<details id="g-sec{num}"{" open" if num in GUIDE_OPEN else ""}><summary><span class="gn">{num}'
                     f'</span><span>{md_inline(stitle)}</span></summary><div class="gd-body">'
                     f'{md_blocks(body, num, rules)}</div></details>')
    if not parts:
        parts.append(f"<pre>{html.escape(md)}</pre>")
    return "\n".join(parts), rules, title


# ----------------------------------------------------------------------------------------------------------------
# page
# ----------------------------------------------------------------------------------------------------------------
def embed_json(obj) -> str:
    s = json.dumps(obj, ensure_ascii=False, separators=(",", ":"))
    return (s.replace("&", "\\u0026").replace("<", "\\u003c").replace(">", "\\u003e")
            .replace("\u2028", "\\u2028").replace("\u2029", "\\u2029"))


def render_page(data: dict, guide_html: str, guide_title: str) -> str:
    page = TEMPLATE.replace("/*@@CSS@@*/", CSS).replace("<!--@@BODY@@-->", BODY)
    page = page.replace("/*@@JS@@*/", JS1 + JS2 + JS3)
    gv = data["meta"].get("guidelines_version") or ""
    gv_note = f" · rules up to {gv}" if gv and gv not in guide_title else ""
    page = page.replace("@@GUIDE_TITLE@@", html.escape(guide_title) + html.escape(gv_note)).replace("@@GUIDE@@", guide_html)
    return page.replace("@@DATA@@", embed_json(data))


def strip_for_raters(out_notes: list[dict], out_st: list[dict], keep_gold: bool) -> tuple[list[dict], list[dict]]:
    """Keep only the allow-listed keys: no silver, A/B, adjudication or label-derived field reaches a rater file."""
    notes = [{k: n[k] for k in RATER_NOTE_KEYS if k in n} for n in out_notes]
    st = [{k: s[k] for k in RATER_STMT_KEYS if k in s and (keep_gold or k != "gs")} for s in out_st]
    return notes, st


def label_snippets(A: dict, B: dict, limit: int = 40) -> list[str]:
    """Text only the label data contain: adjudicator rationales and A/B comments (not in the guidelines). Used to prove
    that a rater file embeds none of them."""
    guide = GUIDE_FILE.read_text(encoding="utf-8") if GUIDE_FILE.exists() else ""
    texts = [first_text(r, ("rationale", "comment", "reason", "justification"))
             for p in (ADJ_FILE, RESEG_ADJ_FILE) if p.exists() for r in read_jsonl(p)]
    texts += [str(r.get("comment") or "") for r in list(A.values()) + list(B.values())]
    out = []
    for t in texts:
        t = " ".join(t.split())
        frag = t[10:50]
        if len(frag) == 40 and frag not in guide and html.escape(frag, quote=False) == frag and frag not in out:
            out.append(frag)
        if len(out) >= limit:
            break
    return out


def prepare(silver_path: Path = SILVER_FILE, dev_systems=DEV_SYSTEMS, freeze: dict | None = None,
            blind_k: int = BLIND_SUBSET_SIZE) -> dict:
    """Load everything the three builds share. freeze: a loaded systems-freeze manifest (unlocks the real_test notes)."""
    notes = read_jsonl(NOTES_FILE)
    stmts = read_jsonl(STMT_FILE)
    note_order = {n["id"]: k for k, n in enumerate(notes)}
    split_note = {n["id"]: n.get("split", "") for n in notes}
    for st in stmts:
        st["split"] = st.get("split") or split_note[st["note_id"]]
    stmts.sort(key=lambda x: (note_order[x["note_id"]], x["start"]))
    A, B = load_annotator("A"), load_annotator("B")
    sv, source, desc, warnings = load_silver(silver_path, stmts, A)
    defined = ("real_dev", "real_test") if freeze else ("real_dev",)
    dev = system_flags(dev_systems, "real_dev")
    test = system_flags(sfz.prediction_dirs(freeze["manifest"]), "real_test") if freeze else None
    flagged = set(dev["flagged"]) | (set(test["flagged"]) if test else set())
    scope_notes = [n for n in notes if n.get("split") in defined]
    scope_st = [x for x in stmts if x["split"] in defined]
    gold = gold_set(scope_notes, scope_st, {sid: raw_label(v) for sid, v in sv.items()}, A, B, flagged)
    split_of = {x["statement_id"]: x["split"] for x in stmts}
    guide_md = GUIDE_FILE.read_text(encoding="utf-8")
    guide_html, rules, guide_title = build_guide(guide_md)
    segmenters = sorted({str(x.get("segmenter") or "unknown") for x in stmts})
    if len(segmenters) > 1:
        warnings.append(f"statements come from several segmenters: {segmenters}")
    return {"notes": notes, "stmts": stmts, "A": A, "B": B, "sv": sv, "silver_source": source, "silver_desc": desc,
            "warnings": warnings, "freeze": freeze, "defined": defined, "dev_systems": dev, "test_systems": test,
            "gold": gold, "versions": gold_set_versions(gold, split_of), "split_of": split_of,
            "blind": pick_blind_subset(notes, blind_k), "double": double_sample(notes),
            "num_of": {n["id"]: k + 1 for k, n in enumerate(notes)}, "guide_md": guide_md, "guide_html": guide_html,
            "rules": rules, "guide_title": guide_title, "segmenter": "+".join(segmenters),
            "markers": LABEL_MARKERS + tuple(label_snippets(A, B))}


def select_notes(ctx: dict, kind: str) -> list[dict]:
    """The notes a build contains. Locked builds contain no real_test note at all (C-02)."""
    notes = [n for n in ctx["notes"] if n.get("split") in ctx["defined"]]
    blind = set(ctx["blind"])
    if kind == "blind-check":
        return [n for n in notes if n["id"] in blind]
    if kind == "gold":  # the blind-check notes get their gold labels from the blind check (C-05)
        return [n for n in notes if n["id"] not in blind]
    return notes


def build_page(kind: str, ctx: dict) -> tuple[str, dict]:
    """(page HTML, embedded data) of one build; nothing is written."""
    notes = select_notes(ctx, kind)
    ids = {n["id"] for n in notes}
    stmts = [x for x in ctx["stmts"] if x["note_id"] in ids]
    rater = kind != "maintainer"
    gold_ids = set() if kind == "blind-check" else {x["statement_id"] for x in stmts if x["statement_id"] in ctx["gold"]}
    blind = [i for i in ctx["blind"] if i in ids]
    double = [i for i in ctx["double"] if i in ids]
    out_notes, out_st = build_records(notes, stmts, ctx["sv"], ctx["A"], ctx["B"], set(blind), gold_ids, set(double),
                                      ctx["num_of"])
    freeze = ctx["freeze"]
    gold_by_split = collections.Counter(ctx["split_of"][i] for i in gold_ids)
    meta = {"tool_version": TOOL_VERSION, "built_at": datetime.now().astimezone().isoformat(timespec="seconds"),
            "segmenter": ctx["segmenter"], "n_notes": len(out_notes), "n_statements": len(out_st), "names": TEAM,
            "build": kind, "label_free": rater, "modes": BUILD_MODES[kind], "storage": BUILD_STORAGE[kind],
            "blind_subset": blind, "double_sample": double, "test_notes_locked": freeze is None,
            "n_test_notes_withheld": 0 if freeze else sum(1 for n in ctx["notes"] if n.get("split") == "real_test"),
            "systems_freeze_sha256": freeze["sha256"] if freeze else None,
            "systems_freeze_created_at": freeze["created_at"] if freeze else None,
            "guidelines": ctx["guide_title"], "guidelines_version": guide_version(ctx["guide_md"])}
    if kind != "blind-check":
        meta.update({"gold_set_size": len(gold_ids), "gold_set_by_split": dict(sorted(gold_by_split.items())),
                     "gold_set_versions": ctx["versions"], "gold_set_version": gold_set_version(ctx["gold"])})
    if rater:
        out_notes, out_st = strip_for_raters(out_notes, out_st, keep_gold=kind == "gold")
        meta["data_version"] = hashlib.sha1(json.dumps([(x["id"], x["s"], x["e"], x.get("gs", 0)) for x in out_st])
                                            .encode()).hexdigest()[:10]
        meta = {k: meta[k] for k in RATER_META_KEYS if k in meta}
    else:
        meta.update({"data_version": hashlib.sha1(json.dumps([(x["id"], x["sv"]) for x in out_st], sort_keys=True)
                                                  .encode()).hexdigest()[:10],
                     "silver_source": ctx["silver_source"], "silver_desc": ctx["silver_desc"],
                     "silver_counts": dict(collections.Counter(x["sv"]["l"] for x in out_st)),
                     "source_counts": dict(collections.Counter(x["sv"]["src"] for x in out_st)),
                     "dev_systems": ctx["dev_systems"]["found"]})
    data = {"meta": meta, "labels": LABELS, "subtypes": SUBTYPES, "rules": ctx["rules"], "notes": out_notes, "st": out_st}
    return render_page(data, ctx["guide_html"], ctx["guide_title"]), data


def self_check(page: str, kind: str, ctx: dict) -> None:
    """Re-read the page's embedded data and validate it; for rater files, prove that no label data is embedded."""
    m = re.search(r'<script type="application/json" id="ct-data">(.*?)</script>', page, re.S)
    assert m, "embedded data block not found"
    data = json.loads(m.group(1))
    notes = select_notes(ctx, kind)
    ids = {n["id"] for n in notes}
    stmts = [x for x in ctx["stmts"] if x["note_id"] in ids]
    sids = [x["id"] for x in data["st"]]
    want = [x["statement_id"] for x in stmts]
    assert len(sids) == len(set(sids)) == len(want) and set(sids) == set(want), "statement ids differ from the source"
    assert data["meta"]["n_statements"] == len(want), "meta.n_statements differs from the statements file"
    assert [n["id"] for n in data["notes"]] == [n["id"] for n in notes], "note ids differ from the selection"
    src = {x["statement_id"]: x["text"] for x in stmts}
    for x in data["st"]:
        assert data["notes"][x["n"]]["text"][x["s"]:x["e"]] == src[x["id"]], f"offset mismatch {x['id']}"
    in_rows = sorted(r for n in data["notes"] for r in n["rows"] if isinstance(r, int))
    assert in_rows == list(range(len(sids))), "every statement must be rendered exactly once"
    flagged = {x["id"] for x in data["st"] if "gs" in x}
    assert all(x["gs"] == 1 for x in data["st"] if "gs" in x), "gold-set flag must be the bare value 1"
    if kind == "blind-check":
        assert not flagged and set(ids) == set(ctx["blind"]), "the blind-check file holds the blind subset, no gold flags"
    else:
        assert flagged == {i for i in want if i in ctx["gold"]}, "embedded gold set differs from finalize_labels.gold_set"
        assert data["meta"]["gold_set_versions"] == ctx["versions"], "gold_set_versions mismatch"
    if kind == "gold":
        assert not ids & set(ctx["blind"]), "the gold file must not hold the blind-check notes (their gold is the blind check)"
    test_ids = [n["id"] for n in ctx["notes"] if n.get("split") == "real_test"]
    if ctx["freeze"] is None:
        assert all(n["split"] != "real_test" for n in data["notes"]), "a locked build holds a real_test note"
        leaked = [t for t in test_ids if f'"{t}#' in page or f'"id":"{t}"' in page]
        assert not leaked, f"real_test note ids in a locked build: {leaked[:3]}"
    note_split = {n["id"]: n.get("split") for n in ctx["notes"]}
    assert all(note_split[i] == "real_dev" for i in data["meta"]["blind_subset"]), "blind subset must be real_dev"
    if kind == "maintainer":
        for x in data["st"]:
            assert x["sv"]["l"] in LABELS, f"bad silver label {x['id']}"
            if x["sv"]["src"].startswith("agreed") and x["a"]["l"] and x["b"]["l"]:
                assert x["a"]["l"] == x["b"]["l"] == x["sv"]["l"], f"A/B labels joined to the wrong statement: {x['id']}"
        assert not [x["id"] for x in data["st"] if x["sv"]["l"] == "CRITICAL" and "gs" not in x], \
            "a silver CRITICAL statement is outside the gold set"
    else:
        assert data["meta"]["label_free"] is True and set(data["meta"]) <= set(RATER_META_KEYS), "rater META not clean"
        assert all(set(x) <= set(RATER_STMT_KEYS) for x in data["st"]), "a rater record carries a non-allowed key"
        assert all(set(n) <= set(RATER_NOTE_KEYS) for n in data["notes"]), "a rater note carries a non-allowed key"
        found = [mk for mk in ctx["markers"] if mk in page]
        assert not found, f"label data in a rater file: {found[:3]}"
        assert data["meta"]["modes"] == BUILD_MODES[kind], "rater file offers a non-rater mode"
    assert not re.search(r"""(?:src|href)\s*=\s*["']?\s*(?:https?:)?//""", page, re.I), "external resource found"
    assert "@import" not in page and "<link" not in page.lower(), "external stylesheet found"
    assert len(page.encode("utf-8")) < MAX_BYTES, "file too large"


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--build", choices=["all", *BUILD_FILES], default="all", help="which file(s) (default: all three)")
    for kind in BUILD_FILES:
        ap.add_argument(f"--{kind}", dest="build", action="store_const", const=kind, help=f"= --build {kind}")
    ap.add_argument("--out-dir", type=Path, default=OUT_DIR, help="default: %(default)s")
    ap.add_argument("--out", type=Path, help="output file (a single --build only)")
    ap.add_argument("--silver", type=Path, default=SILVER_FILE, help="silver labels JSONL (default: %(default)s)")
    ap.add_argument("--blind-subset", type=int, default=BLIND_SUBSET_SIZE,
                    help="real_dev notes in the blind-check subset (default: %(default)s)")
    ap.add_argument("--dev-systems", nargs="+", default=list(DEV_SYSTEMS), metavar="DIR",
                    help="prediction folders whose real_dev flags join the gold set (rule e; default: every v1 seed of "
                         "the registered systems, finalize_labels.DEV_SYSTEMS; a missing folder stops the build). "
                         "finalize_labels must get the same list")
    ap.add_argument("--unlock-test-notes", action="store_true",
                    help="phase 2 only: include the 60 real_test notes (requires --systems-freeze)")
    ap.add_argument("--systems-freeze", type=Path, metavar="MANIFEST",
                    help="systems-freeze manifest (consulttrace.real.systems_freeze); required by --unlock-test-notes")
    args = ap.parse_args(argv)
    if args.unlock_test_notes and not args.systems_freeze:
        ap.error("--unlock-test-notes requires --systems-freeze MANIFEST: the real_test notes open only after every "
                 "final system is frozen (python -m consulttrace.real.systems_freeze)")
    if args.systems_freeze and not args.unlock_test_notes:
        ap.error("--systems-freeze is only used with --unlock-test-notes")
    if args.out and args.build == "all":
        ap.error("--out needs a single --build")
    freeze = sfz.load(args.systems_freeze) if args.unlock_test_notes else None
    ctx = prepare(args.silver, args.dev_systems, freeze, args.blind_subset)
    print(f"notes {len(ctx['notes'])} | statements {len(ctx['stmts']):,} ({ctx['segmenter']}) | silver: {ctx['silver_desc']}")
    dev = ctx["dev_systems"]
    print(f"rule (e) real_dev systems found ({len(dev['found'])}, all listed): "
          f"{', '.join(Path(d).name for d in dev['found'])}")
    if ctx["test_systems"]:
        t = ctx["test_systems"]
        print(f"rule (e) real_test systems (systems freeze {freeze['sha256'][:12]}, {freeze['created_at']}): "
              f"{', '.join(Path(d).name for d in t['found'])}")
    for sp, c in rule_contributions(ctx["gold"], ctx["split_of"]).items():
        print(f"gold set {sp}: {c['n']} statements | rule adds (a→f order) {c['adds']} | hits {c['hits']} | "
              f"version {ctx['versions'][sp]}")
    blind_st = [x for x in ctx["stmts"] if x["note_id"] in set(ctx["blind"])]
    print(f"blind check: {len(ctx['blind'])} real_dev notes, {len(blind_st)} statements: {ctx['blind']}")
    print(f"double-labelled sample ({len(ctx['double'])} notes): the blind-check notes + real_test "
          f"{[i for i in ctx['double'] if i not in ctx['blind']]}")
    print("real_test notes: " + ("INCLUDED (phase 2, systems frozen)" if freeze else "left out of every file (locked)"))
    kinds = list(BUILD_FILES) if args.build == "all" else [args.build]
    for kind in kinds:
        page, data = build_page(kind, ctx)
        self_check(page, kind, ctx)
        out = args.out or args.out_dir / BUILD_FILES[kind]
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(page, encoding="utf-8")
        m = data["meta"]
        print(f"wrote {out} ({out.stat().st_size / 1024:,.0f} KB): {m['n_notes']} notes, {m['n_statements']:,} statements"
              + (f", gold set {m['gold_set_size']}" if "gold_set_size" in m else "")
              + (" — label-free, checked" if m["label_free"] else " — MAINTAINER, embeds the labels, NOT FOR RATERS"))
    if args.build == "all" and args.out_dir == OUT_DIR:
        for name in OLD_FILES:
            if (OUT_DIR / name).exists():
                (OUT_DIR / name).unlink()
                print(f"removed {OUT_DIR / name} (pre-C-01 tool with the labels under a rater-facing name)")
    for w in ctx["warnings"]:
        print("WARNING", w)
    return 0


# ----------------------------------------------------------------------------------------------------------------
# HTML template (CSS, body and script are kept in separate constants for readability)
# ----------------------------------------------------------------------------------------------------------------
TEMPLATE = """<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<meta name="color-scheme" content="light">
<title>ConsultTrace · real-note label verification</title>
<style>
/*@@CSS@@*/
</style>
</head>
<body>
<!--@@BODY@@-->
<script type="application/json" id="ct-data">@@DATA@@</script>
<script>
/*@@JS@@*/
</script>
</body>
</html>
"""

CSS = r"""
:root{
  --desk:#E1E7E4;--desk-2:#D0D9D5;--desk-3:#B9C5C0;
  --paper:#FFFFFF;--paper-2:#F6F8F7;
  --ink:#1B2125;--ink-2:#525D66;--ink-3:#7F8A92;--ink-4:#B7BFC5;
  --rule:#E0E5E3;--rule-2:#CBD4D0;
  --pen:#2343A8;--pen-dark:#1A3488;--pen-wash:#E9EEFC;--pen-wash-2:#F4F6FE;
  --warn:#8E420F;--warn-wash:#FFF3E2;--warn-line:#E8C196;
  --f-doc:Charter,"Iowan Old Style","Bitstream Charter","Sitka Text",Cambria,Georgia,serif;
  --f-ui:"Avenir Next",Avenir,"Segoe UI",system-ui,-apple-system,"Helvetica Neue",Arial,sans-serif;
  --f-mono:"SF Mono",ui-monospace,Menlo,Consolas,"Liberation Mono",monospace;
  --flag-col:140px;--text-x:200px;
}
.f-crit{--fill:#C62828;--fill-ink:#FFFFFF;--line:#B3261E}
.f-hist{--fill:#5B7090;--fill-ink:#FFFFFF;--line:#4E6282}
.f-ro{--fill:#0E8487;--fill-ink:#FFFFFF;--line:#0B6E71}
.f-done{--fill:#7448AC;--fill-ink:#FFFFFF;--line:#65399D}
.f-plan{--fill:#EFAA0E;--fill-ink:#2E2100;--line:#8A5E00}
.f-oth{--fill:#DEE2E6;--fill-ink:#3E4851;--line:#6C767F}
.f-none{--fill:#FFFFFF;--fill-ink:#525D66;--line:#8D979E}
*,*::before,*::after{box-sizing:border-box}
html,body{height:100%;margin:0}
body{font:13px/1.45 var(--f-ui);color:var(--ink);background:var(--desk);-webkit-font-smoothing:antialiased;text-rendering:optimizeLegibility}
[hidden]{display:none!important}
button,input,select{font:inherit;color:inherit}
:focus-visible{outline:2px solid var(--pen);outline-offset:2px}
.mono{font-family:var(--f-mono)}
kbd{display:inline-block;min-width:15px;font:600 9.5px/1 var(--f-mono);text-align:center;padding:2px 3px;border:1px solid currentColor;border-radius:3px;opacity:.62;margin-right:6px}
button{font:500 12.5px/1 var(--f-ui);background:var(--paper);border:1px solid var(--rule-2);border-radius:6px;padding:7px 10px;cursor:pointer;white-space:nowrap}
button:hover{border-color:var(--ink-3)}
button:disabled{opacity:.42;cursor:default}
button:disabled:hover{border-color:var(--rule-2)}
button.primary{background:var(--pen);border-color:var(--pen);color:#fff;font-weight:600}
button.primary:hover{background:var(--pen-dark);border-color:var(--pen-dark)}
button.ghost{background:transparent;border-color:transparent}
button.ghost:hover{background:var(--desk)}
button.icon{min-width:30px;padding:6px 8px;font-weight:600}

/* ---------- frame ---------- */
#app{display:flex;flex-direction:column;height:100vh}
#topbar{display:flex;align-items:center;flex-wrap:wrap;gap:8px 12px;padding:8px 14px;background:var(--paper);border-bottom:1px solid var(--rule-2);position:relative;z-index:5}
.brand{display:flex;align-items:baseline;gap:9px;margin-right:4px}
.wm{font:700 15px/1 var(--f-ui);letter-spacing:.01em}
.wm-sub{font:600 10px/1 var(--f-mono);letter-spacing:.13em;text-transform:uppercase;color:var(--ink-3)}
[data-mode=blind] .wm-sub,[data-mode=gold_blind] .wm-sub{color:var(--pen)}
.tabs{display:flex;gap:2px;background:var(--desk);padding:2px;border-radius:8px}
.tabs button{border:0;background:transparent;padding:6px 12px;border-radius:6px;color:var(--ink-2)}
.tabs button[aria-selected=true]{background:var(--paper);color:var(--ink);font-weight:600;box-shadow:0 1px 2px rgba(27,33,37,.12)}
.gprog{display:flex;align-items:center;gap:8px;font:500 11.5px var(--f-mono);color:var(--ink-2)}
.bar{display:inline-block;height:5px;border-radius:3px;background:var(--desk);overflow:hidden}
.bar i{display:block;height:100%;background:var(--pen);border-radius:3px}
.gprog .bar{width:120px}
.spacer{flex:1}
.save{font:500 11px var(--f-mono);color:var(--ink-3);min-width:72px;text-align:right}
.save.err{color:#B3261E;font-weight:600}
.who{font-weight:600;max-width:240px;overflow:hidden;text-overflow:ellipsis}
#listToggle{display:none}
.banner{padding:7px 16px;font-size:12.5px;border-bottom:1px solid var(--rule-2);background:var(--pen-wash-2)}
.banner.warn{background:var(--warn-wash);border-color:var(--warn-line);color:#4A2A0C}
.banner code{font:12px var(--f-mono)}
#body{flex:1;display:flex;min-height:0}

/* ---------- note list ---------- */
#sidebar{width:300px;flex:none;display:flex;flex-direction:column;min-height:0;background:var(--desk);border-right:1px solid var(--desk-2)}
.sb-head{display:grid;gap:6px;padding:12px 12px 8px}
.sb-head input,.sb-head select{width:100%;padding:7px 9px;border:1px solid var(--rule-2);border-radius:6px;background:var(--paper);font-size:12.5px}
.sb-count{font:500 11px var(--f-mono);color:var(--ink-3);padding:0 2px}
#noteList{flex:1;overflow:auto;padding:0 8px 20px}
.ni{display:grid;gap:3px;width:100%;text-align:left;background:transparent;border:1px solid transparent;border-radius:7px;padding:8px 10px 9px;margin:1px 0;white-space:normal;line-height:1.3}
.ni:hover{background:rgba(255,255,255,.55);border-color:transparent}
.ni.on{background:var(--paper);border-color:var(--rule-2);box-shadow:inset 3px 0 0 var(--pen)}
.ni-top{display:flex;align-items:baseline;gap:8px;font:500 10.5px/1.2 var(--f-mono);color:var(--ink-3)}
.ni-num{color:var(--ink-2);font-weight:600}
.ni-split{margin-left:auto}
.ni-split.dev{color:var(--pen)}
.ni-bs{color:var(--pen);border:1px solid #BFCBF0;border-radius:3px;padding:0 3px}
.ni-gs{font:500 10.5px var(--f-mono);color:var(--ink-3);white-space:nowrap}
.ni-name{font:600 13px/1.3 var(--f-ui);color:var(--ink);overflow:hidden;text-overflow:ellipsis;white-space:nowrap}
.ni-meta{display:flex;align-items:center;gap:7px;font-size:11.5px;color:var(--ink-2)}
.ni-spec{overflow:hidden;text-overflow:ellipsis;white-space:nowrap}
.ni-count{margin-left:auto;font:500 10.5px var(--f-mono);color:var(--ink-2);white-space:nowrap}
.ni.done .ni-count{color:var(--pen);font-weight:700}
.ni-dis{font:600 9.5px/1 var(--f-mono);color:#fff;background:var(--ink);padding:2px 4px;border-radius:3px;white-space:nowrap}
.ni .bar{width:100%;height:3px;background:var(--desk-2)}
.empty{padding:16px 10px;color:var(--ink-2)}

/* ---------- note pane ---------- */
#main{flex:1;min-width:0;display:flex;flex-direction:column;min-height:0}
#notesView,#summaryView{flex:1;min-height:0;display:flex;flex-direction:column;position:relative}
#toolbar{display:flex;align-items:center;flex-wrap:wrap;gap:8px 10px;padding:8px 18px;border-bottom:1px solid var(--desk-2)}
.switch{display:inline-flex;align-items:center;gap:8px;font-weight:600;cursor:pointer;user-select:none;margin-left:6px}
.switch input{appearance:none;-webkit-appearance:none;width:30px;height:18px;margin:0;border-radius:9px;background:var(--desk-3);position:relative;cursor:pointer;transition:background .15s}
.switch input::after{content:"";position:absolute;top:2px;left:2px;width:14px;height:14px;border-radius:50%;background:#fff;box-shadow:0 1px 2px rgba(0,0,0,.25);transition:transform .15s}
.switch input:checked{background:var(--pen)}
.switch input:checked::after{transform:translateX(12px)}
.tb-info{font:500 11px var(--f-mono);color:var(--ink-2)}
#scroller,.scroller2{flex:1;overflow:auto;padding:22px 26px 240px 46px}
.scroller2{padding-bottom:60px}
.paper{position:relative;max-width:1060px;margin:0 auto;background:var(--paper);border-radius:3px;box-shadow:0 1px 1px rgba(27,33,37,.06),0 12px 32px -14px rgba(27,33,37,.22);padding:22px 0 28px}

/* note header */
.nh{position:relative;padding:2px 22px 16px var(--text-x);border-bottom:1px solid var(--rule)}
.nh-num{position:absolute;left:0;top:0;width:var(--flag-col);padding-right:24px;text-align:right;font:600 36px/1 var(--f-mono);letter-spacing:-.03em;color:var(--desk-3)}
.nh-eyebrow{display:flex;flex-wrap:wrap;gap:3px 14px;font:500 11px/1.4 var(--f-mono);color:var(--ink-3)}
.nh-eyebrow .dev{color:var(--pen)}
.nh-print{display:none;font:500 10px var(--f-mono);color:var(--ink-3);margin-bottom:6px}
.nh-title{font:600 24px/1.2 var(--f-doc);margin:5px 0 9px;letter-spacing:-.005em}
.nh-prog{display:flex;flex-wrap:wrap;align-items:center;gap:6px 12px;font-size:12px;color:var(--ink-2)}
.nh-prog .bar{width:150px}
.done-tag{color:var(--pen);font-weight:700}

/* statements */
#rows{padding:2px 0 8px}
.hd{display:flex;align-items:center;gap:10px;margin:20px 22px 6px var(--text-x);font:600 10.5px/1.3 var(--f-mono);letter-spacing:.12em;text-transform:uppercase;color:var(--ink-2)}
.hd::after{content:"";flex:1;height:1px;background:var(--rule)}
.hd.t{font:italic 13px/1.4 var(--f-doc);letter-spacing:0;text-transform:none;color:var(--ink-3)}
.hd.t::after{display:none}
.hid{margin:3px 22px 3px var(--text-x);font:500 11px/1.4 var(--f-mono);color:var(--ink-3);letter-spacing:.02em}
.row{display:grid;grid-template-columns:var(--flag-col) 26px 34px minmax(0,1fr) auto;align-items:start;position:relative;padding:1px 22px 1px 0;cursor:pointer}
.row.np{margin-top:6px}
.row::before{content:"";position:absolute;left:var(--flag-col);right:0;top:0;bottom:0;border-radius:0 4px 4px 0;pointer-events:none}
.row:hover::before{background:var(--paper-2)}
.row.is-sel::before{background:var(--pen-wash);box-shadow:inset 3px 0 0 var(--pen)}
.row>*{position:relative}
.flag{margin:2px 10px 0 -18px;min-height:22px;padding:4px 8px 4px 12px;border-radius:5px 2px 2px 5px;display:flex;flex-direction:column;justify-content:center;gap:1px;font:600 9.5px/1.15 var(--f-ui);letter-spacing:.07em;text-transform:uppercase;white-space:nowrap;overflow:hidden}
.flag span{overflow:hidden;text-overflow:ellipsis}
.flag .fs{font-weight:500;font-size:9px;letter-spacing:.05em}
.flag.pencil{background:var(--paper);color:var(--line);border:1px dashed var(--line);border-color:color-mix(in srgb,var(--line) 58%,#fff)}
.flag.inked{background:var(--fill);color:var(--fill-ink);border:1px solid var(--fill);box-shadow:0 1px 1px rgba(27,33,37,.12)}
.f-none.pencil{border-style:dotted}
.tick{display:flex;justify-content:center;padding-top:6px;color:var(--pen)}
.tick svg{width:15px;height:15px}
.tick .ring{width:8px;height:8px;margin-top:3px;border-radius:50%;border:1.5px solid var(--ink-4)}
.mk{font:500 12px/1.9 var(--f-mono);color:var(--ink-3);text-align:right;padding-right:9px;white-space:nowrap}
.tx{font:15px/1.55 var(--f-doc);padding:1px 0 1px 1px;overflow-wrap:anywhere}
.bd{display:flex;flex-wrap:wrap;justify-content:flex-end;align-items:center;gap:4px;padding:4px 0 0 12px;max-width:240px}
.bdg{display:inline-block;font:600 9.5px/1 var(--f-mono);padding:3px 5px;border-radius:3px;white-space:nowrap;letter-spacing:.02em;border:1px solid transparent}
.bdg.unc{color:var(--ink-2);border:1px dashed var(--ink-3);background:var(--paper)}
.bdg.ab{color:#fff;background:var(--ink)}
.bdg.adj{color:var(--pen);border-color:#BCC9F0;background:var(--pen-wash-2);cursor:help;font-weight:600}
.bdg.adj:hover{border-color:var(--pen)}
.bdg.need{color:#fff;background:#C62828}
.bdg.stale{color:var(--warn);border-color:var(--warn-line);background:var(--warn-wash)}
.bdg.a1{color:#9F1F1A;border-color:#F3D3D1;background:#FDF0EF;cursor:help}
#app:not([data-mode=gold_blind]) .gold-ctl{display:none!important}
.was{font:500 10.5px/1.3 var(--f-ui);color:var(--ink-3);white-space:nowrap}
.was s{text-decoration-thickness:1px}
/* Gold (blind) mode: statements outside the gold set are read-only context */
.row.ctx{cursor:default}
.row.ctx:hover::before{background:none}
.row.ctx .tx{color:var(--ink-3)}
.row.ctx .flag{visibility:hidden}

/* ---------- inspector dock ---------- */
#dock{position:absolute;left:0;right:0;bottom:0;background:rgba(255,255,255,.97);border-top:1px solid var(--rule-2);box-shadow:0 -10px 24px -16px rgba(27,33,37,.28);padding:10px 18px 12px;display:grid;gap:8px;z-index:4}
.dk-ctx{display:flex;flex-wrap:wrap;align-items:center;gap:5px 14px;font-size:12px;color:var(--ink-2);min-height:20px}
.dk-ctx .sid{font:600 11.5px var(--f-mono);color:var(--ink)}
.dk-ctx .sec{font:600 10px var(--f-mono);letter-spacing:.1em;text-transform:uppercase}
.vstate{font:600 10.5px var(--f-mono);color:var(--ink-3)}
.vstate.on{color:var(--pen)}
.kv{display:inline-flex;align-items:center;gap:5px}
.kv b{font:600 9.5px var(--f-mono);letter-spacing:.08em;text-transform:uppercase;color:var(--ink-3)}
.kv.dis{background:var(--paper-2);border:1px solid var(--rule-2);border-radius:5px;padding:2px 6px}
.kv i{font-style:normal;font-weight:700;color:var(--ink-2)}
.src{color:var(--ink-3);font-size:11.5px}
.dk-notes{display:grid;gap:2px;font:13px/1.4 var(--f-doc);color:var(--ink-2);max-height:5.8em;overflow:auto}
.dk-notes b{font:600 9.5px var(--f-mono);letter-spacing:.08em;text-transform:uppercase;color:var(--ink-3);margin-right:6px}
.dk-ctl{display:flex;flex-wrap:wrap;align-items:center;gap:8px 16px}
.dk-grp{display:flex;flex-wrap:wrap;align-items:center;gap:4px}
.dk-grp .lbl{font:600 9.5px var(--f-mono);letter-spacing:.1em;text-transform:uppercase;color:var(--ink-3);margin-right:3px}
.lb{border-left:4px solid var(--fill)}
.lb.on{background:var(--fill);border-color:var(--fill);color:var(--fill-ink);font-weight:600}
.f-oth.lb{border-left-color:#BCC3CA}
.sb.on{background:#C62828;border-color:#C62828;color:#fff;font-weight:600}
#dkSubs.dim .sb:not(:hover){opacity:.6}
.tg.on{background:var(--ink);border-color:var(--ink);color:#fff}
#dock.empty .dk-ctl{opacity:.45;pointer-events:none}
[data-mode=blind] .review-only,[data-mode=gold_blind] .review-only{display:none!important}

/* ---------- chips (dock, summary, guidelines) ---------- */
.chip{display:inline-flex;align-items:center;gap:4px;font:600 9.5px/1 var(--f-ui);letter-spacing:.07em;text-transform:uppercase;padding:3px 6px;border-radius:3px;background:var(--fill);color:var(--fill-ink);white-space:nowrap;vertical-align:1px}
.chip small{font-size:9px;font-weight:500}
.chip.f-none{border:1px dotted var(--line)}
code{font:12px var(--f-mono);background:var(--paper-2);border:1px solid var(--rule);border-radius:3px;padding:0 3px}
code.chip{border:0;font:600 9.5px/1 var(--f-ui);padding:3px 5px}
code.subc{font-size:11px;color:#9F1F1A;background:#FDF0EF;border-color:#F3D3D1}

/* ---------- guidelines ---------- */
#guide{width:390px;flex:none;overflow:auto;background:var(--paper);border-left:1px solid var(--rule-2);padding:14px 18px 60px;font-size:12.5px;line-height:1.5}
.gd-head{display:flex;align-items:flex-start;justify-content:space-between;gap:10px}
.gd-eyebrow{font:600 10px var(--f-mono);letter-spacing:.12em;text-transform:uppercase;color:var(--ink-3)}
.gd-head h2{font:600 19px/1.2 var(--f-doc);margin:3px 0 4px}
.gd-src{color:var(--ink-3);font-size:11.5px;margin:0 0 10px}
.gd-legend{display:flex;flex-wrap:wrap;gap:4px;margin:0 0 12px}
#guide details{border-top:1px solid var(--rule)}
#guide summary{display:flex;gap:9px;align-items:baseline;padding:9px 2px;font:600 12.5px/1.35 var(--f-ui);cursor:pointer;list-style:none}
#guide summary::-webkit-details-marker{display:none}
#guide summary::before{content:"▸";color:var(--ink-3);font-size:10px;transition:transform .15s}
#guide details[open]>summary::before{transform:rotate(90deg)}
.gn{font:600 11px var(--f-mono);color:var(--pen)}
.gd-body{padding:0 2px 12px}
.gd-body p{margin:6px 0}
.gd-body h4{font:600 12.5px var(--f-ui);margin:12px 0 6px}
.gd-body ol,.gd-body ul{padding-left:20px;margin:6px 0}
.gd-body li{margin:4px 0}
.gd-body blockquote{margin:8px 0;padding:8px 12px;border-left:3px solid var(--pen);background:var(--pen-wash-2);font:14px/1.45 var(--f-doc)}
.tw{overflow-x:auto;margin:6px 0}
#guide table{border-collapse:collapse;width:100%;font-size:12px}
#guide th,#guide td{border-bottom:1px solid var(--rule);padding:5px 6px;text-align:left;vertical-align:top}
#guide th{font:600 10px var(--f-mono);letter-spacing:.06em;text-transform:uppercase;color:var(--ink-3)}
.flash{animation:flash 2.4s ease-out}
@keyframes flash{0%,35%{background:#FFE9A8}100%{background:transparent}}

/* ---------- summary ---------- */
.sum{padding:30px 42px 40px}
.sum h2{font:600 26px/1.2 var(--f-doc);margin:0 0 4px}
.sum .lede{color:var(--ink-2);margin:0 0 22px}
.cards{display:grid;grid-template-columns:repeat(auto-fit,minmax(190px,1fr));gap:12px}
.card{border:1px solid var(--rule);border-radius:6px;padding:14px 16px;background:var(--paper-2)}
.card b{display:block;font:600 28px/1.1 var(--f-mono);letter-spacing:-.02em}
.card span{display:block;margin-top:5px;color:var(--ink-2);font-size:12px}
.sum h3{display:flex;align-items:center;gap:10px;font:600 10.5px/1.3 var(--f-mono);letter-spacing:.12em;text-transform:uppercase;color:var(--ink-2);margin:28px 0 10px}
.sum h3::after{content:"";flex:1;height:1px;background:var(--rule)}
.sum p{margin:6px 0}
table.tbl,table.mx{border-collapse:collapse;font-size:12.5px}
.tbl th,.tbl td{padding:6px 14px 6px 0;text-align:left;border-bottom:1px solid var(--rule)}
.tbl th{font:600 10px var(--f-mono);letter-spacing:.06em;text-transform:uppercase;color:var(--ink-3)}
.mx th,.mx td{padding:6px 9px;border:1px solid var(--rule);text-align:right;font:500 12px var(--f-mono)}
.mx thead th,.mx tbody th{background:var(--paper-2);text-align:left}
.mx .corner{font:500 10.5px var(--f-ui);color:var(--ink-3);text-align:left}
.mx td.dg{color:var(--ink-3);background:var(--paper-2)}
.mx td.hot{background:var(--pen-wash);color:var(--pen-dark);font-weight:700}
.mx td.z{color:var(--ink-4)}
.mx td.tot{color:var(--ink-2)}
.trans{display:flex;flex-wrap:wrap;gap:6px 18px;list-style:none;padding:0;margin:10px 0 0}
.trans li{display:flex;align-items:center;gap:6px}
.trans b{font:700 12px var(--f-mono)}
.stats{display:flex;flex-wrap:wrap;gap:8px 26px;margin:8px 0 14px}
.stats div b{display:block;font:600 22px/1.1 var(--f-mono)}
.stats div span{color:var(--ink-2);font-size:12px}
.cl{display:grid;grid-template-columns:118px auto minmax(0,1fr);gap:12px;align-items:baseline;width:100%;text-align:left;border:0;border-bottom:1px solid var(--rule);border-radius:0;padding:8px 4px;background:none;white-space:normal;line-height:1.4}
.cl:hover{background:var(--paper-2)}
.cl .mono{font-size:11px;color:var(--ink-2)}
.cl-tx{font:14px/1.45 var(--f-doc)}
.cl-pair{display:flex;align-items:center;gap:5px;white-space:nowrap}
.ok{color:var(--ink-2)}

/* ---------- start screen & dialogs ---------- */
.overlay{position:fixed;inset:0;z-index:50;display:flex;align-items:center;justify-content:center;padding:28px;overflow:auto;background:var(--desk)}
.modal{background:rgba(27,33,37,.42);z-index:60}
.cover{position:relative;width:min(600px,100%);margin:auto;background:var(--paper);border-radius:3px;box-shadow:0 1px 1px rgba(27,33,37,.06),0 26px 60px -26px rgba(27,33,37,.4);padding:34px 40px 26px 44px}
.cover-tabs{position:absolute;left:-130px;top:40px;z-index:-1;display:grid;gap:7px;width:146px}
.cover-tabs span{display:block;padding:6px 10px 6px 11px;border-radius:5px 2px 2px 5px;background:var(--fill);color:var(--fill-ink);font:600 9.5px/1.15 var(--f-ui);letter-spacing:.07em;text-transform:uppercase;white-space:nowrap;box-shadow:0 1px 2px rgba(27,33,37,.15)}
.cover-tabs kbd{opacity:.75;margin-right:5px;font-size:9px;border-width:0;padding:0;min-width:0}
.eyebrow{font:600 10.5px var(--f-mono);letter-spacing:.13em;text-transform:uppercase;color:var(--ink-3);margin:0 0 10px}
.cover h1{font:600 31px/1.12 var(--f-doc);margin:0 0 10px;letter-spacing:-.01em}
.lede{font:15px/1.5 var(--f-doc);color:var(--ink-2);margin:0 0 22px}
.field{display:grid;gap:6px;margin:0 0 18px;font-weight:600}
.field input{font:15px var(--f-ui);padding:10px 12px;border:1px solid var(--rule-2);border-radius:7px}
.modes{border:0;padding:0;margin:0 0 14px;display:grid;gap:8px}
.modes legend{font-weight:600;margin-bottom:6px;padding:0}
.mode{display:flex;gap:11px;align-items:flex-start;padding:11px 13px;border:1px solid var(--rule-2);border-radius:8px;cursor:pointer}
.mode:has(input:checked){border-color:var(--pen);background:var(--pen-wash-2);box-shadow:inset 3px 0 0 var(--pen)}
.mode input{margin:3px 0 0;accent-color:var(--pen)}
.mode b{display:block;font-size:13.5px}
.mode small{display:block;color:var(--ink-2);font-size:12.5px;line-height:1.4;margin-top:2px}
.resume{min-height:2.6em;color:var(--ink-2);font-size:12.5px;margin:0 0 12px}
.maint-warn{background:var(--warn-wash);border:1px solid var(--warn-line);color:#4A2A0C;border-radius:6px;padding:9px 12px;font-size:12.5px;margin:0 0 14px}
.cover-actions{display:flex;gap:10px;align-items:center}
button.big{padding:11px 18px;font-size:14px}
.fine{color:var(--ink-3);font-size:11.5px;line-height:1.5;margin:18px 0 0;border-top:1px solid var(--rule);padding-top:12px}
.help-card{width:min(640px,100%);padding:28px 32px 24px}
.help-card h2{font:600 22px/1.2 var(--f-doc);margin:0 0 14px}
.keys{border-collapse:collapse;width:100%;font-size:13px}
.keys td{padding:6px 0;border-bottom:1px solid var(--rule);vertical-align:top}
.keys td:first-child{width:200px;white-space:nowrap}
.keys kbd{opacity:.85;margin-right:3px;font-size:10.5px;padding:2px 5px}
.help-card p{color:var(--ink-2);margin:12px 0}
#toast{position:fixed;left:50%;bottom:150px;transform:translateX(-50%);max-width:min(680px,86vw);background:var(--ink);color:#fff;padding:9px 14px;border-radius:7px;font-size:12.5px;line-height:1.4;box-shadow:0 8px 24px rgba(0,0,0,.2);opacity:0;pointer-events:none;transition:opacity .15s;z-index:70}
#toast.on{opacity:1}

/* ---------- responsive ---------- */
#notesView{container-type:inline-size}
@container (max-width:1020px){
  .dk-ctl{gap:6px 10px}
  .dk-ctl button{padding:6px 7px;font-size:12px}
  .dk-ctl kbd{margin-right:4px}
}
@media (max-width:1399px){#guide{position:fixed;right:0;top:0;bottom:0;z-index:40;box-shadow:-12px 0 30px rgba(27,33,37,.18)}}
@media (max-width:980px){
  #listToggle{display:inline-block}
  #sidebar{position:fixed;left:0;top:0;bottom:0;z-index:41;transform:translateX(-105%);transition:transform .2s;box-shadow:12px 0 30px rgba(27,33,37,.18)}
  #app.list-open #sidebar{transform:none}
  .gprog .bar{display:none}
}
@media (max-width:700px){
  :root{--flag-col:104px;--text-x:132px}
  #scroller,.scroller2{padding:14px 10px 300px 26px}
  .row{grid-template-columns:var(--flag-col) 22px 6px minmax(0,1fr)}
  .mk{visibility:hidden}
  .bd{grid-column:4;justify-content:flex-start;padding:2px 0 4px;max-width:none}
  .flag{margin-left:-14px;padding-left:9px}
  .nh-num{font-size:26px;padding-right:16px}
  .sum{padding:22px 18px}
  .cover{padding:26px 22px}
  #dock{padding:8px 10px 10px;gap:6px}
  .dk-notes,.dk-ctx .kv,.dk-ctx .src,.dk-ctl kbd,.dk-grp .lbl{display:none!important}
  .dk-ctl,.dk-grp{gap:4px}
  .dk-ctl button{padding:6px 7px;font-size:12px}
}
@media (prefers-reduced-motion:reduce){*,*::before,*::after{transition:none!important;animation:none!important}}

/* ---------- print: the open note (or the summary) only ---------- */
@media print{
  @page{margin:14mm 12mm}
  html,body{height:auto;background:#fff}
  #app{display:block;height:auto}
  #topbar,#banners,#sidebar,#toolbar,#dock,#guide,#toast,.overlay,.hid{display:none!important}
  #body,#main,#notesView,#summaryView{display:block;height:auto;overflow:visible}
  #scroller,.scroller2{overflow:visible;height:auto;padding:0 0 0 20px}
  .paper{box-shadow:none;max-width:none;padding-top:0}
  .row,.hd,.cl,.card,.mx{break-inside:avoid}
  .row.is-sel::before,.row:hover::before{background:none;box-shadow:none}
  .nh-print{display:block}
  .flag,.chip,.bdg,.bar i,.mx td.hot{-webkit-print-color-adjust:exact;print-color-adjust:exact}
}
"""

BODY = r"""
<noscript><p style="padding:24px;font:16px sans-serif">This tool needs JavaScript. Open it in Chrome or Safari with JavaScript enabled.</p></noscript>
<div id="app" data-mode="review">
  <header id="topbar">
    <button id="listToggle" class="ghost icon" type="button" aria-label="Show the note list" title="Notes">☰</button>
    <div class="brand"><span class="wm">ConsultTrace</span><span class="wm-sub" id="modeTag">Real-note labels</span></div>
    <nav class="tabs" role="tablist" aria-label="View">
      <button type="button" role="tab" id="tabNotes" aria-selected="true">Notes</button>
      <button type="button" role="tab" id="tabSummary" aria-selected="false">Summary</button>
    </nav>
    <div class="gprog" title="Verified statements across all notes"><span class="bar"><i id="gBar"></i></span><span id="gTxt"></span></div>
    <span class="spacer"></span>
    <span id="saveState" class="save" role="status"></span>
    <button id="undoBtn" type="button" disabled title="Undo the last change (⌘Z / Ctrl+Z)">Undo</button>
    <button id="importBtn" type="button" title="Restore labels from a file made with Export">Import</button>
    <input type="file" id="importFile" accept=".json,application/json" hidden>
    <button id="exportBtn" type="button" class="primary" title="Download your labels as a JSON file">Export</button>
    <button id="guideBtn" type="button" aria-pressed="false" title="Guidelines quick reference (G)">Guidelines</button>
    <button id="helpBtn" type="button" class="icon" title="Keyboard shortcuts (?)" aria-label="Keyboard shortcuts">?</button>
    <button id="whoBtn" type="button" class="who" title="Switch annotator or mode"></button>
  </header>
  <div id="banners"></div>
  <div id="body">
    <aside id="sidebar" aria-label="Notes">
      <div class="sb-head">
        <input id="searchIn" type="search" placeholder="Search id, title, specialty" aria-label="Search notes" autocomplete="off">
        <select id="listFilter" aria-label="Which notes to list">
          <option value="all">All notes</option>
          <option value="todo">Not finished</option>
          <option value="done">Finished</option>
          <option value="dis" class="review-only">With A≠B disagreements</option>
          <option value="blind">Blind subset</option>
          <option value="double" class="gold-only">Double-labelled sample</option>
          <option value="real_dev">real_dev only</option>
          <option value="real_test">real_test only</option>
          <option value="odd">Odd # (share 1)</option>
          <option value="even">Even # (share 2)</option>
        </select>
        <div class="sb-count" id="listCount"></div>
      </div>
      <div id="noteList" role="listbox" aria-label="Notes"></div>
    </aside>
    <main id="main">
      <section id="notesView" aria-label="Note">
        <div id="toolbar">
          <button id="prevNote" type="button" title="Previous note (←)">← Prev</button>
          <button id="nextNote" type="button" title="Next note (→)">Next →</button>
          <label class="switch" id="filterLabel"><input type="checkbox" id="filterChk"> <span id="filterTxt">Decision-relevant only</span> <kbd>F</kbd></label>
          <span class="tb-info" id="filterInfo"></span>
          <span class="spacer"></span>
          <button id="bulkBtn" type="button"></button>
        </div>
        <div id="scroller">
          <article class="paper" id="paper">
            <header class="nh" id="noteHead"></header>
            <div id="rows" role="listbox" aria-label="Statements"></div>
          </article>
        </div>
        <div id="dock" aria-label="Selected statement">
          <div class="dk-ctx" id="dkCtx"></div>
          <div class="dk-notes" id="dkNotes" hidden></div>
          <div class="dk-ctl">
            <div class="dk-grp" id="dkLabels" role="group" aria-label="Label">
              <button type="button" class="lb f-crit" data-label="CRITICAL"><kbd>1</kbd>Critical</button>
              <button type="button" class="lb f-hist" data-label="HISTORY"><kbd>2</kbd>History</button>
              <button type="button" class="lb f-ro" data-label="RULED_OUT"><kbd>3</kbd>Ruled out</button>
              <button type="button" class="lb f-done" data-label="DONE_INPATIENT"><kbd>4</kbd>Done inpatient</button>
              <button type="button" class="lb f-plan" data-label="INPATIENT_PLAN"><kbd>5</kbd>Inpatient plan</button>
              <button type="button" class="lb f-oth" data-label="OTHER"><kbd>6</kbd>Other</button>
            </div>
            <div class="dk-grp" id="dkSubs" role="group" aria-label="Critical subtype" title="Choosing a subtype also sets the label to Critical">
              <span class="lbl">Critical</span>
              <button type="button" class="sb" data-sub="MED_START"><kbd>S</kbd>Med start</button>
              <button type="button" class="sb" data-sub="MED_CHANGE"><kbd>C</kbd>Med change</button>
              <button type="button" class="sb" data-sub="FOLLOW_UP_TEST"><kbd>T</kbd>Follow-up test</button>
              <button type="button" class="sb" data-sub="FOLLOW_UP_VISIT"><kbd>V</kbd>Follow-up visit</button>
              <button type="button" class="sb" data-sub="MONITORING"><kbd>M</kbd>Monitoring</button>
              <button type="button" class="sb" data-sub="RESTRICTION"><kbd>R</kbd>Restriction</button>
            </div>
            <div class="dk-grp">
              <button type="button" id="dkUnc" class="tg" aria-pressed="false"><kbd>U</kbd>Uncertain</button>
              <button type="button" id="dkA1" class="tg gold-ctl" aria-pressed="false" disabled><kbd>A</kbd>A1: med-list / narrative only</button>
              <button type="button" id="dkReset" title="Back to the pre-label and not verified (Backspace)"><kbd>⌫</kbd>Reset</button>
              <button type="button" id="dkVerify" class="primary" title="Verify this label and go to the next statement (Enter)"><kbd>↵</kbd>Verify &amp; next</button>
            </div>
          </div>
        </div>
      </section>
      <section id="summaryView" hidden aria-label="Summary">
        <div class="scroller2"><article class="paper sum" id="sumPaper"></article></div>
      </section>
    </main>
    <aside id="guide" hidden aria-label="Guidelines">
      <div class="gd-head">
        <div><div class="gd-eyebrow">Quick reference</div><h2>Annotation guidelines</h2></div>
        <button id="guideClose" type="button" class="ghost icon" aria-label="Close the guidelines">×</button>
      </div>
      <p class="gd-src">@@GUIDE_TITLE@@ · docs/annotation_guidelines.md, sections 1–8 (copied when this file was built).</p>
      <div class="gd-legend">
        <span class="chip f-crit">1 Critical</span><span class="chip f-hist">2 History</span><span class="chip f-ro">3 Ruled out</span>
        <span class="chip f-done">4 Done inpatient</span><span class="chip f-plan">5 Inpatient plan</span><span class="chip f-oth">6 Other</span>
      </div>
      @@GUIDE@@
    </aside>
  </div>
</div>

<div id="start" class="overlay" hidden>
  <form id="startForm" class="cover" autocomplete="off">
    <div class="cover-tabs" aria-hidden="true">
      <span class="f-crit"><kbd>1</kbd>Critical</span><span class="f-hist"><kbd>2</kbd>History</span><span class="f-ro"><kbd>3</kbd>Ruled out</span>
      <span class="f-done"><kbd>4</kbd>Done inpatient</span><span class="f-plan"><kbd>5</kbd>Inpatient plan</span><span class="f-oth"><kbd>6</kbd>Other</span>
    </div>
    <p class="eyebrow">ConsultTrace · real-note labels</p>
    <p class="maint-warn" id="maintWarn" hidden></p>
    <h1>Human labels for the real notes</h1>
    <p class="lede" id="startLede"></p>
    <label class="field"><span>Your name</span><input id="nameIn" list="teamNames" required spellcheck="false" placeholder="e.g. David Levin"></label>
    <datalist id="teamNames"></datalist>
    <fieldset class="modes">
      <legend>Mode</legend>
      <label class="mode"><input type="radio" name="mode" value="gold_blind"><span><b>Gold (blind)</b><small id="goldModeTxt">The gold standard. No pre-labels and no A/B hints: label the gold set of each note (the other statements are shown as context). Each note is labelled by one of you; the notes tagged double by both.</small></span></label>
      <label class="mode"><input type="radio" name="mode" value="blind"><span><b>Blind</b><small>No pre-labels and no A/B hints. Label every statement of the blind subset (real_dev notes) from scratch, to measure human agreement.</small></span></label>
      <label class="mode"><input type="radio" name="mode" value="review"><span><b>Review</b><small>Silver labels are filled in. Confirm or correct each one; statements where annotators A and B disagreed are marked. Anchored on silver: not used for the gold standard.</small></span></label>
    </fieldset>
    <p id="resumeInfo" class="resume" aria-live="polite"></p>
    <div class="cover-actions">
      <button type="submit" id="startBtn" class="primary big">Start reviewing</button>
      <button type="button" id="startCancel" class="ghost" hidden>Back to my session</button>
    </div>
    <p class="fine" id="startFine"></p>
  </form>
</div>

<div id="help" class="overlay modal" hidden role="dialog" aria-modal="true" aria-labelledby="helpTitle">
  <div class="cover help-card">
    <h2 id="helpTitle">Keyboard shortcuts</h2>
    <table class="keys">
      <tr><td><kbd>1</kbd>–<kbd>6</kbd></td><td>Label: Critical, History, Ruled out, Done inpatient, Inpatient plan, Other</td></tr>
      <tr><td><kbd>S</kbd><kbd>C</kbd><kbd>T</kbd><kbd>V</kbd><kbd>M</kbd><kbd>R</kbd></td><td>Critical with subtype: med start, med change, follow-up test, follow-up visit, monitoring, restriction</td></tr>
      <tr><td><kbd>U</kbd></td><td>Flag / unflag uncertain</td></tr>
      <tr><td><kbd>A</kbd></td><td>Gold (blind) mode, Critical labels only: flag / unflag “A1: med-list / narrative only” — Critical only because of rule A1/A2 (a drug started or changed in hospital that continues at home, written as a medication-list or narrative line rather than as the consultant’s own advice)</td></tr>
      <tr><td><kbd>Enter</kbd></td><td>Verify the label and go to the next statement</td></tr>
      <tr><td><kbd>↓</kbd><kbd>↑</kbd> or <kbd>J</kbd><kbd>K</kbd></td><td>Next / previous statement (nothing is verified)</td></tr>
      <tr><td><kbd>→</kbd><kbd>←</kbd></td><td>Next / previous note in the list</td></tr>
      <tr><td><kbd>N</kbd></td><td>Jump to the next unverified statement</td></tr>
      <tr><td><kbd>⇧</kbd>+<kbd>1</kbd>–<kbd>6</kbd></td><td>Give that label to every unverified statement in the current section (Review and the maintainer file’s Blind mode only; such labels are exported with bulk: true). Off in the blind check and in Gold (blind) mode: every label is set one by one</td></tr>
      <tr><td><kbd>⌫</kbd></td><td>Reset the statement to its pre-label, not verified</td></tr>
      <tr><td><kbd>F</kbd></td><td>Decision-relevant statements only, on / off · Gold (blind) mode: hide / show the context statements outside the gold set</td></tr>
      <tr><td><kbd>G</kbd></td><td>Guidelines panel, show / hide</td></tr>
      <tr><td><kbd>⌘</kbd>/<kbd>Ctrl</kbd>+<kbd>Z</kbd></td><td>Undo (also undoes bulk actions)</td></tr>
      <tr><td><kbd>?</kbd> · <kbd>Esc</kbd></td><td>Open / close this list</td></tr>
    </table>
    <p>Changing a label, subtype or the uncertain flag also marks the statement verified. Dashed flags are pre-labels nobody has checked yet; solid flags with a blue tick are verified.</p>
    <button type="button" id="helpClose" class="primary">Close</button>
  </div>
</div>
<div id="toast" role="status" aria-live="polite"></div>
"""

JS1 = r"""
(() => {
'use strict';
/* ================= data ================= */
const DATA = JSON.parse(document.getElementById('ct-data').textContent);
const META = DATA.meta, NOTES = DATA.notes, ST = DATA.st, RULES = DATA.rules || {};
const LABELS = DATA.labels, SUBS = DATA.subtypes;
const CLS = {CRITICAL: 'crit', HISTORY: 'hist', RULED_OUT: 'ro', DONE_INPATIENT: 'done', INPATIENT_PLAN: 'plan', OTHER: 'oth'};
const NICE = {CRITICAL: 'Critical', HISTORY: 'History', RULED_OUT: 'Ruled out', DONE_INPATIENT: 'Done inpatient', INPATIENT_PLAN: 'Inpatient plan', OTHER: 'Other'};
const NICE_SUB = {MED_START: 'Med start', MED_CHANGE: 'Med change', FOLLOW_UP_TEST: 'Follow-up test', FOLLOW_UP_VISIT: 'Follow-up visit', MONITORING: 'Monitoring', RESTRICTION: 'Restriction'};
const SUB_KEY = {s: 'MED_START', c: 'MED_CHANGE', t: 'FOLLOW_UP_TEST', v: 'FOLLOW_UP_VISIT', m: 'MONITORING', r: 'RESTRICTION'};
const PLAIN = new Set(['OTHER', 'HISTORY']);
const ID = new Map(ST.map((s, i) => [s.id, i]));
const BLIND_SET = new Set(META.blind_subset || []);
const DOUBLE_SET = new Set(META.double_sample || []);
const TEST_LOCKED = !!META.test_notes_locked;
/* the file kind: label-free rater files (blind check, gold) embed no silver, A or B label at all */
const BUILD = META.build || 'maintainer', LABEL_FREE = !!META.label_free, HAS_SILVER = !LABEL_FREE;
const MODES = META.modes || ['review', 'blind', 'gold_blind'];
const N_LOCKED = META.n_test_notes_withheld != null ? META.n_test_notes_withheld : NOTES.filter(n => n.split === 'real_test').length;
NOTES.forEach(n => { n.lk = TEST_LOCKED && n.split === 'real_test'; n.gk = 0; });
ST.forEach(s => { if (s.gs) NOTES[s.n].gk++; });
const MODE_NAME = {review: 'Review', blind: 'Blind', gold_blind: 'Gold (blind)'};
const A1_HELP = 'A1 only: Critical only because of rule A1/A2 — a drug started or changed in hospital that continues at home, '
  + 'written as a medication-list or narrative line rather than as the consultant’s own advice.';
const LS = META.storage || 'consulttrace.annotation.v1';
const TICK = '<svg viewBox="0 0 16 16" aria-hidden="true"><path d="M2.6 8.7l3.5 3.4 7.4-8.3" fill="none" stroke="currentColor" stroke-width="2.3" stroke-linecap="round" stroke-linejoin="round"/></svg>';

/* ================= helpers ================= */
const $ = id => document.getElementById(id);
const $$ = sel => Array.from(document.querySelectorAll(sel));
const esc = v => String(v == null ? '' : v).replace(/[&<>"']/g, c => ({'&': '&amp;', '<': '&lt;', '>': '&gt;', '"': '&quot;', "'": '&#39;'})[c]);
const fmt = n => Number(n).toLocaleString('en-US');
const pct = (a, b) => (b ? Math.round(100 * a / b) : 0);
const plural = (n, w) => `${fmt(n)} ${w}${n === 1 ? '' : 's'}`;
const parseJSON = s => { try { return s ? JSON.parse(s) : null; } catch (e) { return null; } };
const textOf = i => NOTES[ST[i].n].text.slice(ST[i].s, ST[i].e);
const specName = sp => { const t = String(sp || '').replace(/^other:/, '').replace(/_/g, ' '); return t.charAt(0).toUpperCase() + t.slice(1); };
const when = iso => (iso ? new Date(iso).toLocaleString('en-GB', {day: 'numeric', month: 'short', hour: '2-digit', minute: '2-digit'}) : '');
function hashStr(s) { let h = 2166136261; for (let i = 0; i < s.length; i++) { h ^= s.charCodeAt(i); h = Math.imul(h, 16777619); } return (h >>> 0).toString(36); }
function slug(s) {
  const t = String(s || '').trim();
  const b = t.toLowerCase().normalize('NFKD').replace(/[^a-z0-9]+/g, '-').replace(/^-+|-+$/g, '');
  return b || (t ? 'u' + hashStr(t) : 'anonymous');
}
function labelText(x) { return x && x.l ? x.l + (x.l === 'CRITICAL' ? ' / ' + (x.st || 'no subtype') : '') : '—'; }
function chip(l, st) {
  if (!l) return '<span class="chip f-none">—</span>';
  return `<span class="chip f-${CLS[l]}">${esc(NICE[l])}${l === 'CRITICAL' && st ? `<small>· ${esc(NICE_SUB[st] || st)}</small>` : ''}</span>`;
}
function ruleInfo(code) {
  if (!code) return null;
  const k = String(code).trim();
  let m = /^A\s*0*(\d{1,2})$/i.exec(k);
  if (m) { const key = 'A' + m[1]; return {label: 'rule ' + key, short: key, text: RULES[key] || '', anchor: 'g-' + key}; }
  m = /^(?:sec(?:tion)?\.?|§)\s*(\d{1,2})(?:\.(\d{1,2}))?$/i.exec(k);
  if (m) { const num = m[1] + (m[2] ? '.' + m[2] : ''); return {label: '§' + num, short: '§' + num, text: RULES['sec' + num] || '', anchor: 'g-sec' + num.replace('.', '-')}; }
  return {label: k, short: k, text: '', anchor: null};
}
function srcText(v) {
  switch (v.src) {
    case 'agreed': return 'A and B agreed';
    case 'agreed+resegment-copied': return 'A and B agreed on the unsplit statement (copied to its parts after re-segmentation)';
    case 'adjudicated': { const r = ruleInfo(v.r); return 'adjudicated' + (r ? ' · ' + r.label : ''); }
    case 'resegment-adjudicated': { const r = ruleInfo(v.r); return 're-adjudicated after re-segmentation' + (r ? ' · ' + r.label : ''); }
    case 'temp-A': return 'temporary pre-label (annotator A)';
    case 'fallback-A': return 'annotator A (missing from the silver file)';
    default: return v.src || 'silver';
  }
}
const isAdj = v => v.src === 'adjudicated' || v.src === 'resegment-adjudicated';

/* ================= state ================= */
let S = null;            // {annotator, mode, entries:{sid:{l,st,u,v,t,pre}}, pos, filter, listFilter, guide, revealed, saved_at, exported_at}
let storageOK = true, saveTimer = null, toastTimer = null;
let curNote = 0, sel = null, VIS = [], LIST = [], tab = 'notes';
let undoStack = [];
const stateKey = (mode, name) => `${LS}.${mode}.${slug(name)}`;
function lsGet(k) { try { return localStorage.getItem(k); } catch (e) { storageOK = false; return null; } }
function lsSet(k, v) { try { localStorage.setItem(k, v); return true; } catch (e) { storageOK = false; return false; } }
function newState(name, mode) {
  return {v: 1, annotator: name, mode, entries: {}, pos: {note: null, sel: {}}, filter: false,
    listFilter: mode === 'blind' && BLIND_SET.size ? 'blind' : 'all', guide: false, revealed: false,
    created_at: new Date().toISOString(), saved_at: null, exported_at: null};
}
const review = () => !!S && S.mode === 'review';
const goldMode = () => !!S && S.mode === 'gold_blind';
/* Gold (blind) mode labels the gold set only; every other statement is read-only context there. */
const labelable = i => !goldMode() || !!ST[i].gs;
/* An entry exists only for statements the annotator verified (or labelled, in blind modes). Everything else shows
   the pre-label: the silver label in review mode, nothing in the blind modes. */
function cur(i) {
  const e = S.entries[ST[i].id];
  if (e) return e;
  if (!review()) return {l: null, st: null, u: false, v: false};
  const v = ST[i].sv;
  return {l: v.l, st: v.st || null, u: !!v.u, v: false};
}
function isChanged(i, c) { const v = ST[i].sv; return HAS_SILVER && !!c.l && (c.l !== v.l || (c.l === 'CRITICAL' && (c.st || null) !== (v.st || null))); }
function isStale(i, e) { const v = ST[i].sv; return HAS_SILVER && !!(e && e.pre) && (e.pre[0] !== v.l || (e.pre[1] || null) !== (v.st || null)); }
/* bulk actions (Verify remaining, Label the rest OTHER, Shift+1-6) only where they cannot shortcut a gold label:
   Review and the maintainer file's Blind mode; every label they set is exported with bulk: true */
const bulkAllowed = () => !!S && !goldMode() && !LABEL_FREE;
/* v = done, k = to do: every statement of the note, or its gold set in Gold (blind) mode */
function noteStats(n) {
  const note = NOTES[n], g = goldMode();
  let v = 0, ch = 0, k = 0;
  for (let i = note.i0; i < note.i0 + note.k; i++) {
    if (g && !ST[i].gs) continue;
    k++;
    const e = S.entries[ST[i].id];
    if (e) { v++; if (isChanged(i, e)) ch++; }
  }
  return {v, ch, k};
}
function isRelevant(i) {
  const s = ST[i], c = cur(i);
  if (goldMode()) return !!s.gs;
  return !!(s.rs || (review() && s.rl) || (c.l && !PLAIN.has(c.l)) || c.u);
}
function sanitize() {
  const out = {};
  for (const [sid, e] of Object.entries(S.entries || {})) {
    if (!ID.has(sid) || !e || !LABELS.includes(e.l)) continue;
    const x = {l: e.l, st: e.l === 'CRITICAL' && SUBS.includes(e.st) ? e.st : null, u: !!e.u, v: true, t: e.t || 0};
    if (e.a1 === true && e.l === 'CRITICAL') x.a1 = true;
    if (e.bk === true) x.bk = true;
    if (Array.isArray(e.pre)) x.pre = e.pre;
    out[sid] = x;
  }
  S.entries = out;
  if (!S.pos || typeof S.pos !== 'object') S.pos = {note: null, sel: {}};
  if (!S.pos.sel || typeof S.pos.sel !== 'object') S.pos.sel = {};
}

/* ================= changes & undo ================= */
/* a1 (Gold (blind) mode only): CRITICAL only because of rule A1/A2 — a drug started or changed in hospital that
   continues at home, written as a medication-list or narrative line. Never pre-filled; cleared with CRITICAL. */
function change(i, patch, bulk) {
  if (!labelable(i)) return null;
  const sid = ST[i].id, before = S.entries[sid], c = cur(i);
  const e = Object.assign({l: c.l, st: c.st || null, u: !!c.u, a1: !!c.a1}, patch, {v: true, t: Date.now()});
  if (e.l !== 'CRITICAL') { e.st = null; e.a1 = false; }
  e.u = !!e.u;
  if (!e.a1) delete e.a1;
  if (bulk) e.bk = true;
  if (review() && HAS_SILVER) e.pre = [ST[i].sv.l, ST[i].sv.st || null];
  if (before && before.l === e.l && (before.st || null) === e.st && !!before.u === e.u && !!before.a1 === !!e.a1
      && !!before.bk === !!e.bk) return null;
  S.entries[sid] = e;
  return {sid, before};
}
function commit(desc, changes) {
  changes = changes.filter(Boolean);
  if (!changes.length) return 0;
  undoStack.push({desc, changes});
  if (undoStack.length > 500) undoStack.shift();
  afterChange(changes.map(c => ID.get(c.sid)));
  return changes.length;
}
function undo() {
  const u = undoStack.pop();
  if (!u) { toast('Nothing to undo'); return; }
  for (let k = u.changes.length - 1; k >= 0; k--) {
    const ch = u.changes[k];
    if (ch.before) S.entries[ch.sid] = ch.before; else delete S.entries[ch.sid];
  }
  const idxs = u.changes.map(c => ID.get(c.sid));
  if (tab !== 'notes') setTab('notes');
  if (ST[idxs[0]].n !== curNote) openNote(ST[idxs[0]].n, {sel: idxs[0]});
  afterChange(idxs);
  if (idxs.length === 1 && VIS.includes(idxs[0])) selectRow(idxs[0], true);
  toast('Undone: ' + u.desc);
}
function applyLabel(i, label) {
  const c = cur(i);
  let st = null;
  if (label === 'CRITICAL') {
    if (c.l === 'CRITICAL' && c.st) st = c.st;
    else if (review() && ST[i].sv.l === 'CRITICAL') st = ST[i].sv.st || null;
  }
  commit(NICE[label], [change(i, {l: label, st})]);
  if (label === 'CRITICAL' && !st) toast('Now choose the Critical subtype: S C T V M R');
}
function applySub(i, sub) { commit('Critical · ' + NICE_SUB[sub], [change(i, {l: 'CRITICAL', st: sub})]); }
function toggleUnc(i) {
  const c = cur(i);
  if (!c.l) { toast('Choose a label first (1–6), then flag it uncertain'); return; }
  commit(c.u ? 'Uncertain flag removed' : 'Flagged uncertain', [change(i, {u: !c.u})]);
}
function toggleA1(i) {
  if (!goldMode()) return;
  const c = cur(i);
  if (c.l !== 'CRITICAL') { toast('The A1 flag is for Critical labels only — label the statement Critical first', 3600); return; }
  commit(c.a1 ? 'A1 flag removed' : 'Flagged A1: med-list / narrative only', [change(i, {a1: !c.a1})]);
}
function resetStmt(i) {
  const sid = ST[i].id, before = S.entries[sid];
  if (!before) { toast(review() ? 'Already showing the silver label (not verified)' : 'Already unlabelled'); return; }
  delete S.entries[sid];
  commit(review() ? 'Reset to the silver label' : 'Label cleared', [{sid, before}]);
}
function verifyAndNext() {
  if (sel == null) { moveSel(1); return; }
  const c = cur(sel);
  if (!c.l) { toast('Choose a label first (1–6)'); return; }
  if (c.l === 'CRITICAL' && !c.st) { toast('Choose the Critical subtype first: S C T V M R'); return; }
  if (!c.v || c.bk) commit('Verified', [change(sel, {})]);  // Enter on a bulk-set label confirms it one by one
  moveSel(1);
}
function bulkSet() {
  const note = NOTES[curNote], out = [];
  let skipped = 0;
  if (!bulkAllowed()) return {out, skipped};
  for (let i = note.i0; i < note.i0 + note.k; i++) {
    const c = cur(i);
    if (c.v || !labelable(i)) continue;
    if (review()) { if (PLAIN.has(c.l)) { if (c.u || ST[i].ab) skipped++; else out.push(i); } }
    else if (!c.l) out.push(i);
  }
  return {out, skipped};
}
function bulkApply() {
  if (!bulkAllowed()) { toast('No bulk labelling in this mode: label every statement one by one'); return; }
  const {out, skipped} = bulkSet();
  if (!out.length) { toast(review() ? 'No unverified OTHER/HISTORY statements left in this note' : goldMode() ? 'Every gold-set statement in this note has a label' : 'Every statement in this note has a label'); return; }
  if (review()) commit(`Verified ${plural(out.length, 'OTHER/HISTORY statement')}`, out.map(i => change(i, {}, true)));
  else commit(`Labelled ${plural(out.length, 'statement')} OTHER`, out.map(i => change(i, {l: 'OTHER', st: null}, true)));
  toast(`${review() ? 'Verified' : 'Labelled'} ${plural(out.length, 'statement')}` +
    (skipped ? ` · ${skipped} flagged uncertain or A≠B left for you` : '') + ' · Undo: ⌘Z / Ctrl+Z', 4200);
}
function sectionApply(label) {
  if (!bulkAllowed()) { toast('No section labelling in this mode: label every statement one by one'); return; }
  if (sel == null) return;
  const g = ST[sel].g, note = NOTES[curNote], out = [];
  for (let i = note.i0; i < note.i0 + note.k; i++) if (ST[i].g === g && !cur(i).v && labelable(i)) out.push(i);
  if (!out.length) { toast(goldMode() ? 'Every gold-set statement in this section is already labelled' : 'Every statement in this section is already verified'); return; }
  const sec = ST[sel].sec || 'this section';
  commit(`${NICE[label]} for ${plural(out.length, 'statement')} in ${sec}`,
    out.map(i => change(i, {l: label, st: label === 'CRITICAL' ? (cur(i).st || null) : null}, true)));
  toast(`${NICE[label]} → ${plural(out.length, 'unverified statement')} in ${sec} · Undo: ⌘Z / Ctrl+Z`, 4200);
}
"""

JS2 = r"""
/* ================= rendering: note list ================= */
function listPass(n, q, f) {
  const note = NOTES[n];
  if (note.lk) return false;
  if (q && !`#${note.num} ${note.id} ${note.name} ${note.spec} ${note.split}`.toLowerCase().includes(q)) return false;
  switch (f) {
    case 'todo': { const st = noteStats(n); return st.v < st.k; }
    case 'done': { const st = noteStats(n); return st.v === st.k; }
    case 'dis': return note.ndis > 0;
    case 'blind': return BLIND_SET.has(note.id);
    case 'double': return DOUBLE_SET.has(note.id);
    case 'real_dev': case 'real_test': return note.split === f;
    /* shares follow the note's number among all 80 notes; double-labelled notes belong to both in Gold (blind) mode */
    case 'odd': return note.num % 2 === 1 || (goldMode() && DOUBLE_SET.has(note.id));
    case 'even': return note.num % 2 === 0 || (goldMode() && DOUBLE_SET.has(note.id));
    default: return true;
  }
}
function noteItemHTML(n) {
  const note = NOTES[n], st = noteStats(n), done = st.v === st.k, rv = review(), g = goldMode();
  return `<button type="button" class="ni${n === curNote ? ' on' : ''}${done ? ' done' : ''}" data-n="${n}" role="option" aria-selected="${n === curNote}">`
    + `<span class="ni-top"><span class="ni-num">${String(note.num).padStart(2, '0')}</span><span>${esc(note.id)}</span>`
    + (BLIND_SET.has(note.id) ? '<span class="ni-bs" title="Blind-check subset">blind</span>' : '')
    + (g && DOUBLE_SET.has(note.id) ? '<span class="ni-bs" title="Double-labelled sample: both of you label this note (your progress here is yours only)">double</span>' : '')
    + `<span class="ni-split ${note.split === 'real_dev' ? 'dev' : ''}">${esc(note.split)}</span></span>`
    + `<span class="ni-name" title="${esc(note.name)}">${esc(note.name)}</span>`
    + `<span class="ni-meta"><span class="ni-spec" title="${esc(note.spec)}">${esc(specName(note.spec))}</span>`
    + (rv && note.ndis ? `<span class="ni-dis" title="${plural(note.ndis, 'statement')} where annotators A and B disagreed">A≠B ${note.ndis}</span>` : '')
    + (g ? `<span class="ni-gs" title="Statements to label in this note">gold set ${note.gk} of ${note.k}</span>` : '')
    + `<span class="ni-count">${done ? '✓ ' : ''}${st.v}/${st.k}</span></span>`
    + `<span class="bar"><i style="width:${pct(st.v, st.k)}%"></i></span></button>`;
}
function renderNoteList() {
  const q = $('searchIn').value.trim().toLowerCase(), f = $('listFilter').value, html = [];
  LIST = [];
  for (let n = 0; n < NOTES.length; n++) if (listPass(n, q, f)) { LIST.push(n); html.push(noteItemHTML(n)); }
  const empty = f === 'real_test' && TEST_LOCKED
    ? '<p class="empty">The real_test notes stay closed until every system is frozen (phase 2 of the gold labels).</p>'
    : '<p class="empty">No notes match. Clear the search or choose “All notes”.</p>';
  $('noteList').innerHTML = html.join('') || empty;
  $('listCount').textContent = `${LIST.length} of ${NOTES.length} notes in this file` + (TEST_LOCKED && N_LOCKED ? ` · the ${N_LOCKED} real_test notes are not in it until the systems are frozen` : '');
}
function updateNoteItem(n) { const el = $('noteList').querySelector(`[data-n="${n}"]`); if (el) el.outerHTML = noteItemHTML(n); }

/* ================= rendering: note ================= */
function renderNoteHead() {
  const note = NOTES[curNote], st = noteStats(curNote), rv = review(), g = goldMode();
  $('noteHead').innerHTML = `<div class="nh-num" aria-hidden="true">${String(note.num).padStart(2, '0')}</div>`
    + `<div class="nh-print">ConsultTrace label verification · ${esc(S.annotator)} · ${esc(MODE_NAME[S.mode] || S.mode)} mode · printed ${esc(when(new Date().toISOString()))}</div>`
    + `<div class="nh-eyebrow"><span>#${note.num} of 80</span><span>${esc(note.id)}</span><span>${esc(specName(note.spec))}</span>`
    + `<span class="${note.split === 'real_dev' ? 'dev' : ''}">${esc(note.split)}</span>${BLIND_SET.has(note.id) ? '<span class="dev">blind subset</span>' : ''}`
    + `${g && DOUBLE_SET.has(note.id) ? '<span class="dev" title="Both of you label this note">double-labelled</span>' : ''}${g ? `<span>gold set ${note.gk} of ${note.k}</span>` : ''}</div>`
    + `<h2 class="nh-title">${esc(note.name)}</h2>`
    + `<div class="nh-prog"><span class="bar"><i style="width:${pct(st.v, st.k)}%"></i></span><span class="mono">${st.v} / ${st.k} ${rv ? 'verified' : g ? 'gold-set statements labelled' : 'labelled'}</span>`
    + (st.v === st.k ? '<span class="done-tag">✓ Note complete</span>' : '')
    + (rv && note.ndis ? `<span class="bdg ab" title="Statements where annotators A and B disagreed">A≠B ${note.ndis}</span>` : '')
    + (rv && st.ch ? `<span>${plural(st.ch, 'label')} changed from silver</span>` : '') + '</div>';
}
function flagTitle(i, c) {
  const s = ST[i];
  if (!review()) return c.l ? 'Your label' + (c.u ? ' (flagged uncertain)' : '') + (c.a1 && c.l === 'CRITICAL' ? ' · A1 only' : '') : 'Not labelled yet';
  const t = [`Silver: ${labelText(s.sv)}${s.sv.u ? ' (uncertain)' : ''} — ${srcText(s.sv)}`];
  if (s.a.l && s.b.l) t.push(`A: ${labelText(s.a)}${s.a.u ? ' (uncertain)' : ''} · B: ${labelText(s.b)}${s.b.u ? ' (uncertain)' : ''}${s.ap ? ' (on the unsplit statement)' : ''}`);
  t.push(c.v ? 'Verified by you' : 'Not verified yet');
  return t.join('\n');
}
function adjTitle(s) {
  const r = ruleInfo(s.sv.r);
  let t = (s.sv.src === 'resegment-adjudicated' ? 'Re-adjudicated after re-segmentation' : 'Adjudicated') + (r ? ' · ' + r.label : '');
  if (r && r.text) t += '\n' + r.text;
  if (s.sv.why) t += '\nAdjudicator: ' + s.sv.why;
  return t + '\n(click to open the rule in the guidelines)';
}
function rowHTML(i) {
  const s = ST[i], c = cur(i), rv = review(), b = [];
  if (c.l === 'CRITICAL' && !c.st) b.push('<span class="bdg need" title="Critical needs a subtype: S C T V M R">subtype?</span>');
  if (c.u) b.push('<span class="bdg unc" title="Flagged uncertain">uncertain</span>');
  if (c.a1 && c.l === 'CRITICAL') b.push(`<span class="bdg a1" title="${esc(A1_HELP)}">A1 only</span>`);
  if (rv) {
    const e = S.entries[s.id];
    if (e && isChanged(i, c)) {
      const was = c.l !== s.sv.l ? NICE[s.sv.l] : (NICE_SUB[s.sv.st] || 'no subtype');
      b.push(`<span class="was" title="Silver label: ${esc(labelText(s.sv))}">was <s>${esc(was)}</s></span>`);
    }
    if (s.ab) b.push(`<span class="bdg ab" title="${esc('Annotators disagreed — A: ' + labelText(s.a) + ' · B: ' + labelText(s.b) + (s.ap ? ' (on the unsplit statement)' : ''))}">A≠B</span>`);
    if (isAdj(s.sv)) { const r = ruleInfo(s.sv.r); b.push(`<button type="button" class="bdg adj" data-rule="${esc(s.sv.r || '')}" title="${esc(adjTitle(s))}">adj${r ? ' ' + esc(r.short) : ''}</button>`); }
    if (e && isStale(i, e)) b.push(`<span class="bdg stale" title="${esc('The silver label changed after you verified this statement. Then: ' + e.pre[0] + (e.pre[1] ? ' / ' + e.pre[1] : '') + ' · now: ' + labelText(s.sv))}">silver updated</span>`);
  }
  const sub = c.l === 'CRITICAL' ? `<span class="fs">${c.st ? esc(NICE_SUB[c.st]) : 'no subtype'}</span>` : '';
  return `<div class="row${c.v ? ' is-v' : ''}${s.p ? ' np' : ''}${i === sel ? ' is-sel' : ''}" id="r${i}" data-i="${i}" role="option" aria-selected="${i === sel}">`
    + `<div class="flag f-${c.l ? CLS[c.l] : 'none'} ${c.v ? 'inked' : 'pencil'}" title="${esc(flagTitle(i, c))}"><span>${c.l ? esc(NICE[c.l]) : 'Unlabelled'}</span>${sub}</div>`
    + `<div class="tick" title="${c.v ? 'Verified' : 'Not verified'}">${c.v ? TICK : '<span class="ring"></span>'}</div>`
    + `<div class="mk">${esc(s.mk || '')}</div><div class="tx">${esc(textOf(i))}</div><div class="bd">${b.join('')}</div></div>`;
}
function refreshRow(i) { const el = $('r' + i); if (el) el.outerHTML = rowHTML(i); }
/* a statement outside the gold set, shown for context in Gold (blind) mode: no label, not selectable */
function ctxRowHTML(i) {
  const s = ST[i];
  return `<div class="row ctx${s.p ? ' np' : ''}" id="c${i}" aria-hidden="true"><div class="flag"></div><div class="tick"></div>`
    + `<div class="mk">${esc(s.mk || '')}</div><div class="tx">${esc(textOf(i))}</div><div class="bd"></div></div>`;
}
function computeVIS() {
  const note = NOTES[curNote], g = goldMode();
  VIS = [];
  for (let i = note.i0; i < note.i0 + note.k; i++) if (g ? ST[i].gs : (!S.filter || isRelevant(i))) VIS.push(i);
}
function renderNote() {
  const note = NOTES[curNote], vis = new Set(VIS), g = goldMode(), ctx = g && !S.filter, out = [];
  let pending = [], lastWasStmt = false, hidden = 0;
  const block = r => `<div class="hd${r[0] === 't' ? ' t' : ''}">${esc(r[1])}</div>`;
  const gap = n => `<div class="hid">· · · ${plural(n, 'statement')} ${g ? 'outside the gold set (F shows them)' : 'hidden by the filter'}</div>`;
  for (const r of note.rows) {
    if (Array.isArray(r)) { if (lastWasStmt) pending = []; pending.push(r); lastWasStmt = false; continue; }
    lastWasStmt = true;
    const shown = vis.has(r);
    if (!shown && !ctx) { hidden++; continue; }
    if (hidden) { out.push(gap(hidden)); hidden = 0; }
    for (const h of pending) out.push(block(h));
    pending = [];
    out.push(shown ? rowHTML(r) : ctxRowHTML(r));
  }
  if (hidden) out.push(gap(hidden));
  if (!S.filter) for (const h of pending) out.push(block(h));
  if (!VIS.length) out.push(g ? '<div class="hid">This note has no gold-set statements: nothing to label.</div>'
    : '<div class="hid">No decision-relevant statements in this note. Press F to show all statements.</div>');
  $('rows').innerHTML = out.join('');
  if (sel != null) $('rows').setAttribute('aria-activedescendant', 'r' + sel);
  renderNoteHead();
}
function renderToolbar() {
  if (!S) return;
  const note = NOTES[curNote], {out, skipped} = bulkSet(), btn = $('bulkBtn'), g = goldMode();
  $('filterInfo').textContent = g ? `gold set ${note.gk} of ${note.k} statements${S.filter ? ' · context hidden' : ''}`
    : S.filter ? `${VIS.length} of ${note.k} statements shown` : plural(note.k, 'statement');
  if (review()) {
    btn.textContent = `Verify remaining OTHER/HISTORY (${out.length})`;
    btn.title = 'Verifies every unverified OTHER or HISTORY statement in this note, including ones hidden by the filter. '
      + (skipped ? `${skipped} flagged uncertain or A≠B are skipped — check those one by one. ` : 'Statements flagged uncertain or A≠B are skipped. ') + 'Undo with ⌘Z / Ctrl+Z.';
  } else {
    btn.textContent = `Label the rest OTHER (${out.length})`;
    btn.title = `Gives every unlabelled ${g ? 'gold-set ' : ''}statement in this note the label OTHER (and verifies it). Undo with ⌘Z / Ctrl+Z.`;
  }
  btn.disabled = !out.length;
  btn.hidden = !bulkAllowed();
  $('filterTxt').textContent = g ? 'Gold set only' : 'Decision-relevant only';
  $('filterLabel').title = review()
    ? 'Show only statements whose silver/A/B label is not OTHER or HISTORY, A≠B or uncertain statements, and plan / recommendation / impression sections.'
    : g ? 'Hide the statements outside the gold set (shown dimmed, for context; they are not labelled in this mode).'
      : 'Show only plan / recommendation / impression sections and statements you labelled other than OTHER or HISTORY (pre-labels stay hidden).';
}
function renderTop() {
  if (!S) return;
  const g = goldMode();
  let v = 0, k = 0;
  for (let i = 0; i < ST.length; i++) {
    if (NOTES[ST[i].n].lk || (g && !ST[i].gs)) continue;
    k++;
    if (S.entries[ST[i].id]) v++;
  }
  $('gBar').style.width = pct(v, k) + '%';
  $('gTxt').textContent = `${fmt(v)} / ${fmt(k)} ${review() ? 'verified' : g ? 'gold-set statements labelled' : 'labelled'} · ${pct(v, k)}%`;
  $('exportBtn').title = 'Download your labels as a JSON file' + (S.exported_at ? ` (last export ${when(S.exported_at)})` : ' (not exported yet)');
}
function updateUndo() {
  const u = undoStack[undoStack.length - 1], b = $('undoBtn');
  b.disabled = !u;
  b.title = u ? `Undo: ${u.desc} (⌘Z / Ctrl+Z)` : 'Nothing to undo';
}

/* ================= rendering: dock ================= */
function renderDock() {
  const on = sel != null && !!S;
  $('dock').classList.toggle('empty', !on);
  if (!on) { $('dkCtx').innerHTML = '<span>Select a statement — click it, or press ↓.</span>'; $('dkNotes').hidden = true; return; }
  const s = ST[sel], c = cur(sel), rv = review();
  let h = `<span class="sid">${esc(s.id)}</span><span class="sec">${esc(s.sec || 'No section')}</span>`
    + (c.v ? '<span class="vstate on">✓ verified</span>' : '<span class="vstate">not verified</span>');
  if (rv) {
    h += `<span class="kv"><b>Silver</b>${chip(s.sv.l, s.sv.st)}${s.sv.u ? '<span class="bdg unc">uncertain</span>' : ''}<span class="src">${esc(srcText(s.sv))}</span></span>`;
    if (s.a.l || s.b.l) h += `<span class="kv${s.ab ? ' dis' : ''}" title="${s.ab ? 'Annotators A and B disagreed' : 'Annotators A and B'}${s.ap ? ` — they labelled the unsplit statement ${esc(s.ap)} (segmentation v1)` : ''}"><b>A</b>${chip(s.a.l, s.a.st)}${s.a.u ? '<i title="A flagged uncertain">?</i>' : ''}<b>B</b>${chip(s.b.l, s.b.st)}${s.b.u ? '<i title="B flagged uncertain">?</i>' : ''}${s.ap ? '<i title="A and B labelled the whole statement before re-segmentation split it">unsplit</i>' : ''}</span>`;
  } else {
    h += `<span class="src">${goldMode() ? 'Gold (blind)' : 'Blind'} mode — pre-labels and A/B hints are hidden</span>`;
  }
  $('dkCtx').innerHTML = h;
  const notes = [];
  if (rv) {
    if (s.sv.why) notes.push(`<div><b>Adjudicator</b>${esc(s.sv.why)}</div>`);
    if (s.a.c) notes.push(`<div><b>A</b>${esc(s.a.c)}</div>`);
    if (s.b.c) notes.push(`<div><b>B</b>${esc(s.b.c)}</div>`);
  }
  $('dkNotes').innerHTML = notes.join('');
  $('dkNotes').hidden = !notes.length;
  $$('#dkLabels [data-label]').forEach(b => { const x = b.dataset.label === c.l; b.classList.toggle('on', x); b.setAttribute('aria-pressed', String(x)); });
  $$('#dkSubs [data-sub]').forEach(b => { const x = c.l === 'CRITICAL' && b.dataset.sub === c.st; b.classList.toggle('on', x); b.setAttribute('aria-pressed', String(x)); });
  $('dkSubs').classList.toggle('dim', c.l !== 'CRITICAL');
  $('dkUnc').classList.toggle('on', !!c.u);
  const a1 = $('dkA1'), a1on = c.l === 'CRITICAL' && !!c.a1;
  a1.disabled = !(goldMode() && c.l === 'CRITICAL');
  a1.classList.toggle('on', a1on);
  a1.setAttribute('aria-pressed', String(a1on));
  a1.title = A1_HELP + (a1.disabled ? ' (label the statement Critical first)' : ' (key A)');
  $('dkUnc').setAttribute('aria-pressed', String(!!c.u));
  $('dkReset').disabled = !S.entries[s.id];
}

/* ================= navigation ================= */
function ensureVisible(el, center) {
  const sc = $('scroller'), r = el.getBoundingClientRect(), b = sc.getBoundingClientRect();
  const dockTop = $('dock').getBoundingClientRect().top;
  const bottom = Math.min(b.bottom, dockTop) - 16;
  if (center) { sc.scrollTop += (r.top - b.top) - Math.max(24, (bottom - b.top - r.height) / 2.5); return; }
  const topPad = Math.min(90, (bottom - b.top) * 0.2);
  if (r.top < b.top + topPad) sc.scrollTop -= (b.top + topPad - r.top);
  else if (r.bottom > bottom - 40) sc.scrollTop += r.bottom - (bottom - 40);
}
function selectRow(i, scroll) {
  if (i == null) return;
  const old = sel != null ? $('r' + sel) : null;
  if (old) { old.classList.remove('is-sel'); old.setAttribute('aria-selected', 'false'); }
  sel = i;
  const el = $('r' + i);
  if (el) {
    el.classList.add('is-sel');
    el.setAttribute('aria-selected', 'true');
    $('rows').setAttribute('aria-activedescendant', 'r' + i);
    if (scroll) ensureVisible(el, false);
  }
  S.pos.sel[NOTES[curNote].id] = ST[i].id;
  renderDock();
  scheduleSave();
}
function moveSel(d) {
  if (!VIS.length) { toast('Nothing to select in this view — press F to show all statements'); return false; }
  let p = VIS.indexOf(sel);
  if (p < 0) p = d > 0 ? -1 : VIS.length;
  const q = p + d;
  if (q < 0) { toast('First statement of this note'); return false; }
  if (q >= VIS.length) {
    const st = noteStats(curNote);
    toast(st.v === st.k ? 'Note complete — press → for the next note' : 'End of the note — press N for the next unverified statement');
    return false;
  }
  selectRow(VIS[q], true);
  return true;
}
function openNote(n, opt = {}) {
  if (n == null || n < 0 || n >= NOTES.length) return;
  if (NOTES[n].lk) { toast('The real_test notes stay closed until every system is frozen (phase 2 of the gold labels)', 4200); return; }
  const prev = curNote;
  curNote = n;
  S.pos.note = NOTES[n].id;
  computeVIS();
  let target = opt.sel != null && VIS.includes(opt.sel) ? opt.sel : null;
  if (target == null) { const i = ID.get(S.pos.sel[NOTES[n].id]); if (i != null && VIS.includes(i)) target = i; }
  if (target == null) target = VIS.find(i => !cur(i).v);
  if (target == null) target = VIS.length ? VIS[0] : null;
  sel = target;
  if (sel != null) S.pos.sel[NOTES[n].id] = ST[sel].id;
  renderNote();
  updateNoteItem(prev);
  updateNoteItem(n);
  const item = $('noteList').querySelector(`[data-n="${n}"]`);
  if (item) item.scrollIntoView({block: 'nearest'});
  $('scroller').scrollTop = 0;
  if (sel != null && sel !== VIS[0]) { const el = $('r' + sel); if (el) ensureVisible(el, true); }
  renderDock();
  renderToolbar();
  $('app').classList.remove('list-open');
  scheduleSave();
}
function stepNote(d) {
  const p = LIST.indexOf(curNote);
  const target = p >= 0 ? LIST[p + d] : (d > 0 ? LIST.find(n => n > curNote) : LIST.slice().reverse().find(n => n < curNote));
  if (target == null) { toast(d > 0 ? 'This is the last note in the list' : 'This is the first note in the list'); return; }
  if (tab !== 'notes') setTab('notes');
  openNote(target);
}
function nextUnverified() {
  const p = VIS.indexOf(sel);
  const order = p < 0 ? VIS : VIS.slice(p + 1).concat(VIS.slice(0, p + 1));
  const i = order.find(j => !cur(j).v);
  if (i != null) { selectRow(i, true); return; }
  const st = noteStats(curNote);
  if (st.v < st.k) {
    toast(`No unverified statements in view — ${plural(st.k - st.v, 'more statement')} hidden by the filter. Use “${review() ? 'Verify remaining OTHER/HISTORY' : 'Label the rest OTHER'}” or press F.`, 5200);
    return;
  }
  const pos = Math.max(0, LIST.indexOf(curNote));
  for (let d = 1; d <= LIST.length; d++) {
    const n = LIST[(pos + d) % LIST.length];
    if (n !== curNote) { const s2 = noteStats(n); if (s2.v < s2.k) { openNote(n); toast(`Next note with unverified statements: #${n + 1}`); return; } }
  }
  toast('Every statement in the listed notes is verified');
}
function setFilter(on) {
  S.filter = !!on;
  $('filterChk').checked = S.filter;
  computeVIS();
  if (sel == null || !VIS.includes(sel)) sel = VIS.find(i => !cur(i).v) ?? (VIS.length ? VIS[0] : null);
  renderNote();
  renderDock();
  renderToolbar();
  if (sel != null) { const el = $('r' + sel); if (el) ensureVisible(el, true); }
  scheduleSave();
}
function jumpTo(i) {
  if (NOTES[ST[i].n].lk || !labelable(i)) return;
  if (tab !== 'notes') setTab('notes');
  if (S.filter && !isRelevant(i)) setFilter(false);
  if (ST[i].n !== curNote) openNote(ST[i].n, {sel: i});
  else { selectRow(i, false); const el = $('r' + i); if (el) ensureVisible(el, true); }
}
function afterChange(idxs) {
  const touched = new Set();
  for (const i of idxs) { touched.add(ST[i].n); if (ST[i].n === curNote) refreshRow(i); }
  touched.forEach(updateNoteItem);
  renderNoteHead();
  renderTop();
  renderDock();
  renderToolbar();
  updateUndo();
  if (tab === 'summary') renderSummary();
  scheduleSave();
}

/* ================= feedback & persistence ================= */
function toast(msg, ms = 2800) {
  const t = $('toast');
  t.style.bottom = (tab === 'notes' && !$('notesView').hidden ? $('dock').offsetHeight + 14 : 24) + 'px';
  t.textContent = msg;
  t.classList.add('on');
  clearTimeout(toastTimer);
  toastTimer = setTimeout(() => t.classList.remove('on'), ms);
}
function setBanner(id, html, kind) {
  let el = $('bn-' + id);
  if (!html) { if (el) el.remove(); return; }
  if (!el) { el = document.createElement('div'); el.id = 'bn-' + id; $('banners').appendChild(el); }
  el.className = 'banner ' + (kind || '');
  el.innerHTML = html;
}
function setSaveState(k) {
  const el = $('saveState');
  el.classList.toggle('err', k === 'error');
  if (k === 'pending') el.textContent = 'Saving…';
  else if (k === 'saved') el.textContent = 'Saved ' + new Date().toLocaleTimeString('en-GB', {hour: '2-digit', minute: '2-digit'});
  else {
    el.textContent = 'Not saved';
    setBanner('storage', '<b>Autosave is not working in this browser</b> (local storage is blocked or full). Export regularly so you don’t lose work.', 'warn');
  }
}
function scheduleSave() {
  if (!S) return;
  clearTimeout(saveTimer);
  saveTimer = setTimeout(saveNow, 350);
}
function saveNow() {
  clearTimeout(saveTimer);
  saveTimer = null;
  if (!S) return;
  S.saved_at = new Date().toISOString();
  const ok = lsSet(stateKey(S.mode, S.annotator), JSON.stringify(S)) && lsSet(LS + '.last', JSON.stringify({annotator: S.annotator, mode: S.mode}));
  setSaveState(ok ? 'saved' : 'error');
}
"""

JS3 = r"""
/* ================= summary ================= */
function kappa(pairs, cats) {
  const n = pairs.length;
  if (!n) return NaN;
  const ix = new Map(cats.map((c, k) => [c, k])), ca = cats.map(() => 0), cb = cats.map(() => 0);
  let po = 0;
  for (const [a, b] of pairs) { if (a === b) po++; ca[ix.get(a)]++; cb[ix.get(b)]++; }
  po /= n;
  let pe = 0;
  for (let k = 0; k < cats.length; k++) pe += (ca[k] / n) * (cb[k] / n);
  return pe >= 1 ? 1 : (po - pe) / (1 - pe);
}
const card = (big, small) => `<div class="card"><b>${big}</b><span>${small}</span></div>`;
function matrixHTML(M, rowTitle, colTitle) {
  let t = `<div class="tw"><table class="mx"><thead><tr><th class="corner">${esc(rowTitle)} ↓ · ${esc(colTitle)} →</th>`
    + LABELS.map(l => `<th>${chip(l)}</th>`).join('') + '<th class="corner">Total</th></tr></thead><tbody>';
  for (const a of LABELS) {
    let sum = 0;
    t += `<tr><th>${chip(a)}</th>`;
    for (const b of LABELS) { const x = M[a][b]; sum += x; t += `<td class="${a === b ? 'dg' : x ? 'hot' : 'z'}">${x}</td>`; }
    t += `<td class="tot">${sum}</td></tr>`;
  }
  return t + '</tbody></table></div>';
}
function transitionsHTML(M) {
  const tr = [];
  for (const a of LABELS) for (const b of LABELS) if (a !== b && M[a][b]) tr.push([a, b, M[a][b]]);
  tr.sort((x, y) => y[2] - x[2]);
  return tr.length ? '<ul class="trans">' + tr.map(([a, b, n]) => `<li>${chip(a)} → ${chip(b)} <b>${n}</b></li>`).join('') + '</ul>' : '';
}
function stmtListHTML(list, max = 400) {
  const items = list.slice(0, max).map(i => {
    const s = ST[i], c = cur(i);
    return `<button type="button" class="cl" data-i="${i}"><span class="mono">${esc(s.id)}</span>`
      + `<span class="cl-pair">${chip(s.sv.l, s.sv.st)} → ${chip(c.l, c.st)}</span><span class="cl-tx">${esc(textOf(i))}</span></button>`;
  });
  if (list.length > max) items.push(`<p class="ok">… and ${fmt(list.length - max)} more.</p>`);
  return items.join('');
}
function linkList(list, max = 30) {
  return list.slice(0, max).map(i => `<button type="button" class="ghost" data-i="${i}">${esc(ST[i].id)}</button>`).join(' ')
    + (list.length > max ? ` … and ${fmt(list.length - max)} more` : '');
}
function renderSummary() {
  if (!S) return;
  const rv = review(), g = goldMode();
  let v = 0, N = 0, crit = 0, critV = 0, svCrit = 0, unc = 0, subCh = 0, notesDone = 0, a1n = 0, bulkN = 0;
  const need = [], stale = [], changed = [], openFlags = [], pairs = [], SP = {}, DS = {n: 0, done: 0}, mine = {};
  LABELS.forEach(l => { mine[l] = 0; });
  const M = {};
  LABELS.forEach(a => { M[a] = {}; LABELS.forEach(b => { M[a][b] = 0; }); });
  NOTES.forEach((note, n) => {
    if (note.lk) return;
    const x = SP[note.split] || (SP[note.split] = {notes: 0, done: 0, k: 0, v: 0, crit: 0, ch: 0});
    x.notes++;
    const st = noteStats(n), done = st.v === st.k;
    if (done) { x.done++; notesDone++; }
    if (g && DOUBLE_SET.has(note.id)) { DS.n++; DS.done += done; }
  });
  for (let i = 0; i < ST.length; i++) {
    const s = ST[i];
    if (NOTES[s.n].lk || !labelable(i)) continue;
    const c = cur(i), x = SP[NOTES[s.n].split];
    N++; x.k++;
    if (HAS_SILVER && s.sv.l === 'CRITICAL') svCrit++;
    if (c.l === 'CRITICAL') { crit++; x.crit++; if (!c.st) need.push(i); if (c.a1) a1n++; }
    if (c.u) unc++;
    if (!c.v) { if (rv && (c.u || s.ab)) openFlags.push(i); continue; }
    v++; x.v++;
    mine[c.l]++;
    if (c.bk) bulkN++;
    if (c.l === 'CRITICAL') critV++;
    if (HAS_SILVER) { M[s.sv.l][c.l]++; pairs.push([s.sv.l, c.l]); }
    if (isChanged(i, c)) { changed.push(i); x.ch++; if (c.l === s.sv.l) subCh++; }
    if (rv && isStale(i, S.entries[s.id])) stale.push(i);
  }
  const nNotes = NOTES.filter(n => !n.lk).length, what = g ? 'gold-set statements' : 'statements';
  const h = [];
  h.push(`<h2>Summary</h2><p class="lede">${esc(S.annotator)} · ${rv ? 'Review mode (silver pre-filled)' : g ? 'Gold (blind) mode (no pre-labels; the gold set of each note)' : 'Blind mode (no pre-labels)'} · `
    + (S.exported_at ? `last export ${esc(when(S.exported_at))}` : 'not exported yet') + '</p>');
  h.push('<div class="cards">' + card(fmt(v), `of ${fmt(N)} ${what} ${rv ? 'verified' : 'labelled'} (${pct(v, N)}%)`)
    + card(fmt(notesDone), `of ${nNotes} notes complete`)
    + card(fmt(crit), rv ? `CRITICAL now (${fmt(critV)} verified) · silver had ${fmt(svCrit)}` : `CRITICAL in your labels`)
    + (rv ? card(fmt(changed.length), `labels changed vs silver${subCh ? ` (${subCh} subtype only)` : ''}`) : card(fmt(unc), 'flagged uncertain'))
    + (g ? card(`${DS.done} / ${DS.n}`, 'double-labelled notes complete (both of you label these)') : '')
    + '</div>');
  h.push(`<h3>Progress by split</h3><div class="tw"><table class="tbl"><thead><tr><th>Split</th><th>Notes complete</th><th>${g ? 'Gold-set statements' : 'Statements'} done</th><th>CRITICAL now</th>`
    + (rv ? '<th>Changed vs silver</th>' : '') + '</tr></thead><tbody>'
    + Object.entries(SP).map(([k, x]) => `<tr><td>${esc(k)}</td><td>${x.done} / ${x.notes}</td><td>${fmt(x.v)} / ${fmt(x.k)}</td><td>${x.crit}</td>${rv ? `<td>${x.ch}</td>` : ''}</tr>`).join('')
    + (TEST_LOCKED && N_LOCKED ? `<tr><td>real_test</td><td colspan="${rv ? 4 : 3}">${N_LOCKED} notes, not in this file until every system is frozen (phase 2)</td></tr>` : '')
    + '</tbody></table></div>');
  const compare = () => {
    h.push(`<h3>${rv ? 'Changes vs silver' : 'Your labels vs silver'} (from → to, ${plural(v, 'statement')} done)</h3>`);
    h.push(matrixHTML(M, 'Silver', rv ? 'Your label' : 'Your blind label'));
    h.push(transitionsHTML(M) || '<p class="ok">No changes so far.</p>');
  };
  if (rv) {
    compare();
    h.push('<h3>Needs attention</h3>');
    const att = [];
    if (need.length) att.push(`<p><b>CRITICAL without a subtype (${need.length}):</b> ${linkList(need)}</p>`);
    if (stale.length) att.push(`<p><b>Silver label changed after you verified (${stale.length}):</b> ${linkList(stale)}</p>`);
    if (openFlags.length) att.push(`<p><b>Unverified statements flagged uncertain or A≠B (${openFlags.length}):</b> ${linkList(openFlags)}</p>`);
    h.push(att.join('') || '<p class="ok">Nothing needs attention.</p>');
    h.push(`<h3>Changed statements (${changed.length})</h3>` + (changed.length ? stmtListHTML(changed) : '<p class="ok">You have not changed any silver label yet.</p>'));
    if (bulkN) h.push(`<p class="ok">${plural(bulkN, 'label')} set by a bulk action (exported with <code>bulk: true</code>).</p>`);
  } else if (g || LABEL_FREE) {
    h.push('<h3>Your labels</h3><ul class="trans">' + LABELS.map(l => `<li>${chip(l)} <b>${mine[l]}</b></li>`).join('') + '</ul>'
      + (g ? `<p class="ok">Flagged “A1: med-list / narrative only”: <b>${a1n}</b> of ${plural(crit, 'Critical label')}.</p>` : ''));
    h.push('<h3>Needs attention</h3>' + (need.length ? `<p><b>CRITICAL without a subtype (${need.length}, export needs a subtype):</b> ${linkList(need)}</p>` : '<p class="ok">Nothing needs attention.</p>'));
    h.push('<h3>Comparison with silver</h3><p>' + (LABEL_FREE ? 'This file contains no silver, A or B label. ' : '')
      + (g ? 'After the gold labels are frozen, <code>python -m consulttrace.real.human_agreement</code> reports each of you vs silver and vs each other.'
        : 'When both of you have finished and exported, <code>python -m consulttrace.real.human_agreement</code> compares your exports with each other and with silver. That reveals silver: blind-check exports made after it are not used as gold labels.') + '</p>');
  } else if (!S.revealed) {
    h.push('<h3>Comparison with silver</h3><p>Looking at the comparison shows you where the silver labels differ from yours. Open it only once you have finished the blind subset.</p>'
      + '<p><button type="button" id="revealBtn">Show the comparison with silver</button></p>');
  } else {
    const bin = pairs.map(([a, b]) => [a === 'CRITICAL' ? 'C' : 'N', b === 'CRITICAL' ? 'C' : 'N']);
    const agree = pairs.filter(([a, b]) => a === b).length;
    const k6 = kappa(pairs, LABELS), k2 = kappa(bin, ['C', 'N']);
    h.push('<h3>Agreement with silver</h3><div class="stats">'
      + `<div><b>${pairs.length ? (100 * agree / pairs.length).toFixed(1) + '%' : '—'}</b><span>raw agreement (6 labels)</span></div>`
      + `<div><b>${isNaN(k6) ? '—' : k6.toFixed(3)}</b><span>Cohen’s κ, 6 labels</span></div>`
      + `<div><b>${isNaN(k2) ? '—' : k2.toFixed(3)}</b><span>Cohen’s κ, CRITICAL vs not</span></div>`
      + `<div><b>${fmt(pairs.length)}</b><span>statements compared</span></div></div>`);
    compare();
    h.push(`<h3>Statements that differ (${changed.length})</h3>` + (changed.length ? stmtListHTML(changed) : '<p class="ok">None.</p>'));
  }
  if (!rv && bulkN) h.push(`<p class="ok">${plural(bulkN, 'label')} set by a bulk action (exported with <code>bulk: true</code>).</p>`);
  $('sumPaper').innerHTML = h.join('');
}
function setTab(t) {
  tab = t;
  $('notesView').hidden = t !== 'notes';
  $('summaryView').hidden = t !== 'summary';
  $('tabNotes').setAttribute('aria-selected', String(t === 'notes'));
  $('tabSummary').setAttribute('aria-selected', String(t === 'summary'));
  if (t === 'summary') renderSummary();
}

/* ================= export / import ================= */
function buildExport() {
  const labels = {};
  let nv = 0;
  for (let i = 0; i < ST.length; i++) {
    const c = cur(i);
    if (c.v) nv++;
    labels[ST[i].id] = {label: c.l, subtype: c.l === 'CRITICAL' ? (c.st || null) : null, uncertain: !!c.u, verified: !!c.v, changed_from_silver: goldMode() || !HAS_SILVER ? null : isChanged(i, c), gold_set: !!ST[i].gs};
    if (goldMode()) labels[ST[i].id].a1_only = c.l === 'CRITICAL' && !!c.a1;
    if (c.bk) labels[ST[i].id].bulk = true;
  }
  const exp = {annotator: S.annotator, mode: S.mode, exported_at: new Date().toISOString(), revealed: !!S.revealed,
    tool: {version: META.tool_version, build: BUILD, label_free: LABEL_FREE, built_at: META.built_at, data_version: META.data_version,
      silver_source: META.silver_source || null, segmenter: META.segmenter, gold_set_version: META.gold_set_version || null,
      gold_set_versions: META.gold_set_versions || null, test_notes_locked: TEST_LOCKED,
      systems_freeze_sha256: META.systems_freeze_sha256 || null},
    n_statements: ST.length, n_verified: nv};
  if (goldMode()) Object.assign(exp, {gold_set_size: META.gold_set_size, double_sample: META.double_sample || []});
  exp.labels = labels;
  return exp;
}
function exportText(exp) {
  const head = Object.assign({}, exp);
  delete head.labels;
  const top = JSON.stringify(head, null, 1);
  const rows = Object.keys(exp.labels).map(k => ' ' + JSON.stringify(k) + ': ' + JSON.stringify(exp.labels[k]));
  return top.slice(0, top.lastIndexOf('}')).replace(/\s*$/, '') + ',\n "labels": {\n' + rows.join(',\n') + '\n }\n}\n';
}
function download(name, text) {
  const url = URL.createObjectURL(new Blob([text], {type: 'application/json'}));
  const a = document.createElement('a');
  a.href = url;
  a.download = name;
  document.body.appendChild(a);
  a.click();
  setTimeout(() => { URL.revokeObjectURL(url); a.remove(); }, 2000);
}
function doExport() {
  if (!S) return;
  const noSub = ST.map((s, i) => i).filter(i => { const e = S.entries[ST[i].id]; return e && e.l === 'CRITICAL' && !e.st; });
  if (noSub.length) {  // every gold CRITICAL needs a subtype (C-19)
    toast(`${plural(noSub.length, 'Critical label')} without a subtype — choose one (S C T V M R) before exporting`, 5200);
    jumpTo(noSub[0]);
    return;
  }
  const exp = buildExport(), d = new Date(), p2 = x => String(x).padStart(2, '0');
  const name = `consulttrace_${S.mode}_${slug(S.annotator)}_${d.getFullYear()}${p2(d.getMonth() + 1)}${p2(d.getDate())}-${p2(d.getHours())}${p2(d.getMinutes())}.json`;
  download(name, exportText(exp));
  S.exported_at = exp.exported_at;
  saveNow();
  renderTop();
  if (tab === 'summary') renderSummary();
  toast(`Exported ${fmt(exp.n_verified)} ${review() ? 'verified' : 'labelled'} statements → ${name}`, 4200);
}
async function doImport(file) {
  let o;
  try { o = JSON.parse(await file.text()); } catch (e) { toast(`“${file.name}” is not valid JSON — choose a file made with Export.`, 5000); return; }
  if (!o || typeof o.labels !== 'object' || Array.isArray(o.labels)) { toast(`“${file.name}” has no "labels" — choose a file made with Export.`, 5000); return; }
  if (o.mode === 'synthetic_read') { toast(`“${file.name}” is a synthetic-read export — open it in ConsultTrace_synthetic_read_v2.html.`, 5000); return; }
  const mode = o.mode === 'blind' || o.mode === 'gold_blind' ? o.mode : 'review';
  if (!MODES.includes(mode)) { toast(`“${file.name}” is a ${MODE_NAME[mode]} export; this file offers ${MODES.map(m => MODE_NAME[m]).join(' and ')} only.`, 5200); return; }
  const name = String(o.annotator || '').trim() || S.annotator;
  const entries = {};
  let unknown = 0, invalid = 0, outside = 0;
  for (const [sid, x] of Object.entries(o.labels)) {
    const i = ID.get(sid);
    if (i === undefined) { unknown++; continue; }
    if (!x || !x.verified) continue;
    if (!LABELS.includes(x.label)) { invalid++; continue; }
    const e = {l: x.label, st: x.label === 'CRITICAL' && SUBS.includes(x.subtype) ? x.subtype : null, u: !!x.uncertain, v: true, t: Date.now()};
    if (mode === 'review' && HAS_SILVER) e.pre = [ST[i].sv.l, ST[i].sv.st || null];
    if (mode === 'gold_blind' && x.label === 'CRITICAL' && x.a1_only === true) e.a1 = true;
    if (x.bulk === true) e.bk = true;
    if (mode === 'gold_blind' && !ST[i].gs) outside++;
    entries[sid] = e;
  }
  const n = Object.keys(entries).length;
  const same = mode === S.mode && slug(name) === slug(S.annotator);
  const msg = `Load ${fmt(n)} verified labels from “${file.name}”?\n\nAnnotator: ${name} · ${MODE_NAME[mode]} mode`
    + (unknown ? `\n${unknown} unknown statement ids will be skipped.` : '')
    + (outside ? `\n${outside} labels are outside the current gold set (kept in the file, not shown).` : '')
    + `\n\nThis replaces the progress saved in this browser for ${name} (${MODE_NAME[mode]} mode)` + (same ? '.' : ' and switches to that session.');
  if (!window.confirm(msg)) return;
  saveNow();
  const old = parseJSON(lsGet(stateKey(mode, name)));
  S = Object.assign(newState(name, mode), old && old.entries ? old : {}, {annotator: name, mode, entries, exported_at: o.exported_at || null});
  undoStack = [];
  applySession();
  saveNow();
  toast(`Loaded ${fmt(n)} verified labels from ${file.name}` + (invalid ? ` · ${invalid} invalid labels skipped` : ''), 4500);
}

/* ================= session & start screen ================= */
const START_WORD = {review: ['Start reviewing', 'Continue reviewing'], blind: ['Start blind labelling', 'Continue blind labelling'],
  gold_blind: ['Start gold labelling', 'Continue gold labelling']};
function startMode() { const r = document.querySelector('input[name="mode"]:checked'); return r && MODE_NAME[r.value] ? r.value : null; }
function updateResume() {
  const name = $('nameIn').value.trim(), mode = startMode(), btn = $('startBtn');
  btn.disabled = !name || !mode;
  const st = name && mode ? parseJSON(lsGet(stateKey(mode, name))) : null;
  const n = st && st.entries ? Object.keys(st.entries).length : 0;
  let msg;
  if (!name) msg = 'Type your name to begin — it is written into your export file.';
  else if (!mode) msg = 'Choose a mode.';
  else if (st) msg = `Saved ${MODE_NAME[mode]} progress in this browser: ${fmt(n)} statements ${mode === 'review' ? 'verified' : 'labelled'}${st.saved_at ? ', last saved ' + when(st.saved_at) : ''}.`;
  else msg = `No saved ${MODE_NAME[mode]} progress for this name in this browser — you start fresh${mode === 'review' ? ' from the silver labels' : ''}.`;
  $('resumeInfo').textContent = msg;
  btn.textContent = mode ? START_WORD[mode][st ? 1 : 0] : 'Start';
}
function showStart() {
  if (S) saveNow();
  const last = parseJSON(lsGet(LS + '.last'));
  $('nameIn').value = S ? S.annotator : (last && last.annotator) || '';
  // a first session chooses its mode explicitly, unless the file offers only one
  const mode = S ? S.mode : (last && MODES.includes(last.mode) && last.mode) || (MODES.length === 1 ? MODES[0] : null);
  $$('input[name="mode"]').forEach(r => { r.checked = r.value === mode; });
  $('startCancel').hidden = !S;
  updateResume();
  $('start').hidden = false;
  setTimeout(() => $('nameIn').focus(), 30);
}
function begin(ev) {
  ev.preventDefault();
  const name = $('nameIn').value.trim().replace(/\s+/g, ' '), mode = startMode();
  if (!name || !mode) return;
  if (S) saveNow();
  const st = parseJSON(lsGet(stateKey(mode, name)));
  S = Object.assign(newState(name, mode), st && st.entries ? st : {}, {annotator: name, mode});
  undoStack = [];
  $('start').hidden = true;
  if (document.activeElement) document.activeElement.blur();
  applySession();
  saveNow();
}
function applySession() {
  sanitize();
  const g = goldMode();
  $('app').dataset.mode = S.mode;
  $('whoBtn').textContent = `${S.annotator} · ${MODE_NAME[S.mode] || S.mode}`;
  $('modeTag').textContent = review() ? 'Silver review' : g ? 'Gold labelling · blind' : 'Blind labelling';
  $('filterChk').checked = !!S.filter;
  if (!review() && S.listFilter === 'dis') S.listFilter = 'all';
  if (!g && S.listFilter === 'double') S.listFilter = 'all';
  $$('#listFilter option.review-only').forEach(o => { o.disabled = !review(); o.hidden = !review(); });
  $$('#listFilter option.gold-only').forEach(o => { o.disabled = !g; o.hidden = !g; });
  const opt = v => $('listFilter').querySelector(`option[value="${v}"]`);
  opt('odd').textContent = 'Odd # (share 1)' + (g ? ' + double sample' : '');
  opt('even').textContent = 'Even # (share 2)' + (g ? ' + double sample' : '');
  opt('real_test').textContent = 'real_test only' + (TEST_LOCKED ? ' (locked)' : '');
  const bothSplits = NOTES.some(n => n.split === 'real_dev') && NOTES.some(n => n.split === 'real_test');
  const show = (v, on) => { const o = opt(v); o.hidden = !on; o.disabled = !on; };
  show('blind', BLIND_SET.size > 0 && BUILD !== 'blind-check');
  show('double', g && NOTES.some(n => DOUBLE_SET.has(n.id)));
  show('real_dev', bothSplits);
  show('real_test', bothSplits || (TEST_LOCKED && BUILD === 'maintainer'));
  show('odd', BUILD !== 'blind-check');
  show('even', BUILD !== 'blind-check');
  if (opt(S.listFilter || 'all') && opt(S.listFilter || 'all').disabled) S.listFilter = 'all';
  $('listFilter').value = S.listFilter || 'all';
  if (!$('listFilter').value) $('listFilter').value = 'all';
  $('searchIn').value = '';
  setBanner('tabs', null);
  renderNoteList();
  let n = S.pos.note ? NOTES.findIndex(x => x.id === S.pos.note) : -1;
  if (n < 0 || NOTES[n].lk) n = LIST.length ? LIST[0] : NOTES.findIndex(x => !x.lk);
  openNote(n);
  toggleGuide(!!S.guide, true);
  renderTop();
  updateUndo();
  if (tab === 'summary') renderSummary();
}

/* ================= guidelines & help ================= */
function toggleGuide(force, silent) {
  const show = force === undefined ? $('guide').hidden : !!force;
  $('guide').hidden = !show;
  $('guideBtn').setAttribute('aria-pressed', String(show));
  if (S && !silent) { S.guide = show; scheduleSave(); }
}
function openRule(code) {
  const r = ruleInfo(code);
  toggleGuide(true);
  const el = r && r.anchor ? $(r.anchor) : null;
  if (!el) return;
  const d = el.closest('details');
  if (d) d.open = true;
  const whole = el.tagName === 'DETAILS';
  const hi = whole ? el.querySelector('summary') : el;
  el.scrollIntoView({block: whole ? 'start' : 'center'});
  hi.classList.remove('flash');
  void hi.offsetWidth;
  hi.classList.add('flash');
}
function openHelp() { $('help').hidden = false; $('helpClose').focus(); }
function closeHelp() { $('help').hidden = true; if (document.activeElement) document.activeElement.blur(); }

/* ================= keyboard & mouse ================= */
function keyName(e) {
  if (e.key === '?' || (e.code === 'Slash' && e.shiftKey)) return '?';
  if (/^Digit[1-6]$/.test(e.code)) return (e.shiftKey ? 'S' : '') + e.code.slice(-1);
  if (/^Numpad[1-6]$/.test(e.code)) return e.code.slice(-1);
  if (/^[1-6]$/.test(e.key)) return e.key;
  if (e.key && e.key.length === 1 && /[a-z]/i.test(e.key)) return e.key.toLowerCase();
  if (/^Key[A-Z]$/.test(e.code)) return e.code.slice(3).toLowerCase();  // non-Latin keyboard layouts
  return e.key;
}
function onKey(e) {
  if (!$('start').hidden) { if (e.key === 'Escape' && S) { e.preventDefault(); $('start').hidden = true; } return; }
  if (!$('help').hidden) { if (e.key === 'Escape' || e.key === '?') { e.preventDefault(); closeHelp(); } return; }
  if (!S) return;
  const t = e.target, tag = t && t.tagName;
  if (tag === 'INPUT' || tag === 'TEXTAREA' || tag === 'SELECT' || (t && t.isContentEditable)) { if (e.key === 'Escape') t.blur(); return; }
  if ((e.metaKey || e.ctrlKey) && !e.altKey && !e.shiftKey && (e.code === 'KeyZ' || e.key === 'z' || e.key === 'Z')) { e.preventDefault(); undo(); return; }
  if (e.metaKey || e.ctrlKey || e.altKey) return;
  if ((tag === 'BUTTON' || tag === 'A' || tag === 'SUMMARY') && (e.key === 'Enter' || e.key === ' ')) return;
  const k = keyName(e);
  if (k === '?') { e.preventDefault(); openHelp(); return; }
  if (k === 'g') { e.preventDefault(); toggleGuide(); return; }
  if (k === 'Escape') { $('app').classList.remove('list-open'); if (!$('guide').hidden && window.innerWidth <= 1399) toggleGuide(false); return; }
  if (tab !== 'notes') return;
  if (/^[1-6]$/.test(k)) { e.preventDefault(); if (sel != null) applyLabel(sel, LABELS[+k - 1]); return; }
  if (/^S[1-6]$/.test(k)) { e.preventDefault(); sectionApply(LABELS[+k[1] - 1]); return; }
  if (SUB_KEY[k]) { e.preventDefault(); if (sel != null) applySub(sel, SUB_KEY[k]); return; }
  switch (k) {
    case 'u': e.preventDefault(); if (sel != null) toggleUnc(sel); return;
    case 'a': if (!goldMode()) return; e.preventDefault(); if (sel != null) toggleA1(sel); return;
    case 'Enter': e.preventDefault(); verifyAndNext(); return;
    case 'ArrowDown': case 'j': e.preventDefault(); moveSel(1); return;
    case 'ArrowUp': case 'k': e.preventDefault(); moveSel(-1); return;
    case 'ArrowRight': e.preventDefault(); stepNote(1); return;
    case 'ArrowLeft': e.preventDefault(); stepNote(-1); return;
    case 'n': e.preventDefault(); nextUnverified(); return;
    case 'f': e.preventDefault(); setFilter(!S.filter); return;
    case 'Backspace': case 'Delete': e.preventDefault(); if (sel != null) resetStmt(sel); return;
    default:
  }
}
function onMouseDown(e) {
  // Keep keyboard focus on the page (not on the clicked button) so Enter keeps meaning "verify & next".
  const b = e.target.closest && e.target.closest('button');
  if (!b || b.closest('.overlay')) return;
  e.preventDefault();
  const a = document.activeElement;
  if (a && a !== document.body && a.matches('input,select,textarea,button')) a.blur();
}

/* ================= wiring ================= */
function wire() {
  $('startForm').addEventListener('submit', begin);
  $('nameIn').addEventListener('input', updateResume);
  $$('input[name="mode"]').forEach(r => r.addEventListener('change', updateResume));
  $('startCancel').addEventListener('click', () => { if (S) $('start').hidden = true; });
  $('whoBtn').addEventListener('click', showStart);
  $('tabNotes').addEventListener('click', () => setTab('notes'));
  $('tabSummary').addEventListener('click', () => setTab('summary'));
  $('undoBtn').addEventListener('click', undo);
  $('exportBtn').addEventListener('click', doExport);
  $('importBtn').addEventListener('click', () => $('importFile').click());
  $('importFile').addEventListener('change', e => { const f = e.target.files[0]; e.target.value = ''; if (f) doImport(f); });
  $('guideBtn').addEventListener('click', () => toggleGuide());
  $('guideClose').addEventListener('click', () => toggleGuide(false));
  $('helpBtn').addEventListener('click', openHelp);
  $('helpClose').addEventListener('click', closeHelp);
  $('help').addEventListener('click', e => { if (e.target === $('help')) closeHelp(); });
  $('listToggle').addEventListener('click', () => $('app').classList.toggle('list-open'));
  $('searchIn').addEventListener('input', renderNoteList);
  $('listFilter').addEventListener('change', () => { S.listFilter = $('listFilter').value; renderNoteList(); scheduleSave(); $('listFilter').blur(); });
  $('noteList').addEventListener('click', e => { const b = e.target.closest('.ni'); if (b) { if (tab !== 'notes') setTab('notes'); openNote(+b.dataset.n); } });
  $('rows').addEventListener('click', e => {
    const row = e.target.closest('.row');
    if (!row || row.classList.contains('ctx')) return;
    const i = +row.dataset.i;
    if (i !== sel) selectRow(i, false);
    const adj = e.target.closest('.adj');
    if (adj) openRule(adj.dataset.rule);
  });
  $('filterChk').addEventListener('change', e => { setFilter(e.target.checked); e.target.blur(); });
  $('bulkBtn').addEventListener('click', bulkApply);
  $('prevNote').addEventListener('click', () => stepNote(-1));
  $('nextNote').addEventListener('click', () => stepNote(1));
  $('dkLabels').addEventListener('click', e => { const b = e.target.closest('[data-label]'); if (b && sel != null) applyLabel(sel, b.dataset.label); });
  $('dkSubs').addEventListener('click', e => { const b = e.target.closest('[data-sub]'); if (b && sel != null) applySub(sel, b.dataset.sub); });
  $('dkUnc').addEventListener('click', () => { if (sel != null) toggleUnc(sel); });
  $('dkA1').addEventListener('click', () => { if (sel != null) toggleA1(sel); });
  $('dkReset').addEventListener('click', () => { if (sel != null) resetStmt(sel); });
  $('dkVerify').addEventListener('click', verifyAndNext);
  $('sumPaper').addEventListener('click', e => {
    if (e.target.closest('#revealBtn')) { S.revealed = true; scheduleSave(); renderSummary(); return; }
    const b = e.target.closest('[data-i]');
    if (b) jumpTo(+b.dataset.i);
  });
  document.addEventListener('keydown', onKey);
  document.addEventListener('mousedown', onMouseDown);
  window.addEventListener('beforeunload', () => { if (saveTimer) saveNow(); });
  document.addEventListener('visibilitychange', () => { if (document.visibilityState === 'hidden' && saveTimer) saveNow(); });
  window.addEventListener('storage', e => {
    if (S && e.key === stateKey(S.mode, S.annotator)) setBanner('tabs', '<b>This session is also open in another tab or window.</b> Both autosave to the same place, so keep only one open (close this one, or reload it to pick up the other’s work).', 'warn');
  });
}
function init() {
  $('teamNames').innerHTML = (META.names || []).map(n => `<option value="${esc(n)}"></option>`).join('');
  const TITLE = {'blind-check': 'ConsultTrace · blind check (label-free)', gold: 'ConsultTrace · gold labels (label-free)',
    maintainer: 'ConsultTrace · MAINTAINER FILE — NOT FOR RATERS'};
  document.title = TITLE[BUILD] || document.title;
  $$('input[name="mode"]').forEach(r => { if (!MODES.includes(r.value)) { r.disabled = true; r.closest('label').hidden = true; } });
  const notesTxt = `${plural(NOTES.length, 'MTSamples consultation note')}, ${fmt(ST.length)} statements`;
  $('startLede').textContent = BUILD === 'blind-check'
    ? `The blind check: ${notesTxt}. Both of you label every statement, without any pre-label. These labels measure how well you agree, and they are the gold labels of these notes.`
    : BUILD === 'gold'
      ? `Gold labels: ${notesTxt}; you label the gold set of each note (${fmt(META.gold_set_size || 0)} statements). The file contains no silver, A or B label.`
      : `${notesTxt}. This maintainer file embeds the silver, A and B labels: it is not for raters.`;
  $('goldModeTxt').textContent = `The gold standard. No pre-labels and no A/B hints: label the gold set of each note (${fmt(META.gold_set_size || 0)} of ${fmt(ST.length)} statements; the others are shown as context). Each note is labelled by one of you, the notes tagged double by both.`;
  let pre;
  if (LABEL_FREE) pre = 'This file contains no silver, A or B label and no adjudication.';
  else {
    const sc = META.source_counts || {};
    const agreed = (sc.agreed || 0) + (sc['agreed+resegment-copied'] || 0), adj = (sc.adjudicated || 0) + (sc['resegment-adjudicated'] || 0);
    pre = META.silver_source === 'silver'
      ? `Pre-labels: silver — ${fmt(agreed)} agreed by annotators A and B, ${fmt(adj)} adjudicated.`
      : `Pre-labels: TEMPORARY — ${META.silver_desc}.`;
  }
  $('startFine').textContent = `${pre} Segmentation ${META.segmenter || '?'}${META.guidelines_version ? ', guidelines ' + META.guidelines_version : ''}. Built ${when(META.built_at)} (data ${META.data_version}). Works offline. Progress autosaves in this browser; Export saves a file you can share and merge.`
    + (TEST_LOCKED && N_LOCKED ? ` The ${N_LOCKED} real_test notes are not in this file: they are opened only after every system is frozen.` : '');
  if (!LABEL_FREE) {
    const warn = '<b>Maintainer file — not for raters.</b> It embeds the silver, A and B labels and the adjudicator rationales. '
      + 'Raters use <code>ConsultTrace_blind_check.html</code> and <code>ConsultTrace_gold_tool.html</code>; exports from this file are refused as gold input.';
    setBanner('maint', warn, 'warn');
    $('maintWarn').innerHTML = warn;
    $('maintWarn').hidden = false;
  }
  if (!LABEL_FREE && META.silver_source !== 'silver') {
    setBanner('temp', `<b>Temporary pre-labels:</b> ${esc(META.silver_desc)}. Re-run <code>scripts/build_annotation_tool.py</code> once <code>data/real/labels/real80_silver.jsonl</code> exists — verified labels are kept.`, 'warn');
  }
  if (!lsSet(LS + '.probe', '1')) setSaveState('error');
  if (window.ResizeObserver) {  // keep the last statements scrollable above the dock, whatever its height
    new ResizeObserver(() => { $('scroller').style.paddingBottom = ($('dock').offsetHeight + 56) + 'px'; }).observe($('dock'));
  }
  wire();
  showStart();
}
init();
})();
"""

if __name__ == "__main__":
    sys.exit(main())
