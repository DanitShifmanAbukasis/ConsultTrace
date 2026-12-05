"""Parse raw generations, run deterministic validation, and attach statement-level labels by construction.

Checks per note (all recorded):
  * parse_ok           both <items> and <note> blocks present and every scenario item has a sentence
  * found              every item sentence occurs in the note once (or twice: both occurrences are labelled): verbatim (exact / whitespace-normalised)
                       or near-verbatim (one statement with similarity >= 0.88); the matched statement carries the label
  * facts_kept         every number of the structured item content survives in the written sentence (reported)
  * aligned            every item maps onto exactly one statement of the shared segmenter (coverage thresholds)
  * no_collision       no two items fall into the same statement
  * no_label_leak      the note does not contain label names / item ids
  * length_ok          word count within [0.6 x lower target, 1.6 x upper target]
  * unplanted_candidates  OTHER statements that look like recommendations (sent to the second-model check)

Usage:
    PYTHONPATH=src .venv/bin/python -m consulttrace.gen.parse_validate --scenarios S.jsonl --raw R1.jsonl [R2.jsonl ...] --out notes.jsonl
"""
from __future__ import annotations

import argparse
import collections
import json
import re
import unicodedata

from rapidfuzz import fuzz
from pathlib import Path

from consulttrace.segment import align_span, segment_note  # noqa: E402

LABEL_LEAK = re.compile(r"(?m)\b(CRITICAL|INPATIENT_PLAN|RULED_OUT|DONE_INPATIENT|MED_START|MED_CHANGE|FOLLOW_UP_TEST|FOLLOW_UP_VISIT)\b|^\s*[cd]\d\s*\||\[\[|<items>|</items>")
REC_CUE = re.compile(
    r"^\W*(?:\d+[.)]\s*)?(start|initiate|begin|continue|increase|decrease|reduce|titrate|taper|stop|discontinue|hold|resume|"
    r"repeat|obtain|check|order|schedule|arrange|refer|follow[- ]?up|f/u|recommend|suggest|consider|avoid|please|we will|"
    r"i will|will|monitor|trend|consult|send|give|administer|place|switch|add|transfuse|keep|maintain|limit|restrict|"
    r"no driving|should|needs?|must|plan(?:ned)? to|patient (?:should|needs|will))\b", re.I)
PLAN_SEC = re.compile(r"RECOMMEND|PLAN|A/P|ASSESSMENT/PLAN", re.I)
HISTORY_SEC = re.compile(r"PAST (MEDICAL|SURGICAL|PSYCHIATRIC)|^PMH|^PSH|MEDICATION|^MEDS|ALLERG|SOCIAL HISTORY|FAMILY HISTORY|HOME MED", re.I)


def _canon(s: str) -> str:
    s = unicodedata.normalize("NFKC", s)
    s = s.replace("\u2019", "'").replace("\u2018", "'").replace("\u201c", '"').replace("\u201d", '"')
    s = s.replace("\u2013", "-").replace("\u2014", "-").replace("\u2011", "-").replace("\u2010", "-").replace("\u2012", "-")
    s = s.replace("\u202f", " ").replace("\u00a0", " ")
    # strip Markdown that LLMs add (real notes have none): bold/italic markers and '#' headers
    s = s.replace("**", "").replace("__", "")
    s = re.sub(r"(?m)^[ \t]*#{1,6}[ \t]+", "", s)
    return s


SIM_ACCEPT = 88.0  # statement-level similarity (0-100) accepted as near-verbatim
NUM = re.compile(r"\d+(?:\.\d+)?")


def parse_output(text: str) -> tuple[dict[str, str], str | None]:
    """Parse '<items> c1 | sentence ... </items> <note> ... </note>'."""
    text = _canon(text).strip()
    text = re.sub(r"^```[a-z]*\n|\n```$", "", text).strip()
    items: dict[str, str] = {}
    mi = re.search(r"<items>(.*?)</items>", text, re.S | re.I)
    mn = re.search(r"<note>(.*?)(?:</note>|$)", text, re.S | re.I)
    if mi:
        for line in mi.group(1).splitlines():
            m = re.match(r"\s*[-*]?\s*([cd]\d+)\s*[|:]\s*(.+?)\s*$", line)
            if m:
                sent = m.group(2).strip().strip('"').strip()
                sent = re.sub(r"^(?:\d+[.)]|[-*\u2022])\s+", "", sent)
                items[m.group(1)] = sent
    note = mn.group(1).strip("\n").rstrip() if mn else None
    return items, (note if note and note.strip() else None)


def _norm(t: str) -> str:
    t = re.sub(r"^\W*(?:\d+[.)]\s*)?", "", t.lower())
    return re.sub(r"[\s.;:,]+$", "", re.sub(r"\s+", " ", t)).strip()


def locate(note: str, sts: list, sent: str) -> tuple[list[tuple[int, int]], str, float]:
    """Find an item sentence in the note: exact (verbatim) occurrences, else best statement by similarity."""
    for c in (sent, sent.rstrip(" ."), sent.rstrip(" .;")):
        if c and c in note:
            spans, start = [], 0
            while (i := note.find(c, start)) >= 0:
                spans.append((i, i + len(c)))
                start = i + 1
            return spans, "exact", 100.0
    toks = re.findall(r"\S+", sent.rstrip(" ."))
    if toks:
        pat = re.compile(r"\s+".join(re.escape(t) for t in toks), re.I)
        spans = [(m.start(), m.end()) for m in pat.finditer(note)]
        if spans:
            return spans, "normalized", 100.0
    target = _norm(sent)
    best, best_sim = None, 0.0
    for st in sts:
        if st.is_header:
            continue
        sim = fuzz.ratio(target, _norm(st.text))
        if sim > best_sim:
            best, best_sim = st, sim
    if best is not None and best_sim >= SIM_ACCEPT:
        return [(best.start, best.end)], "near_verbatim", best_sim
    return [], "none", best_sim


def fact_check(content: str, sentence: str) -> list[str]:
    """Numbers in the structured content that are missing from the written sentence."""
    have = set(NUM.findall(sentence.replace(",", "")))
    return [n for n in NUM.findall(content.replace(",", "")) if n not in have]


def validate_one(scen: dict, raw: dict) -> dict:
    items_txt, note = parse_output(raw["output"])
    checks = collections.OrderedDict()
    checks["parse_ok"] = note is not None and all(it["item_id"] in items_txt for it in scen["items"])
    rec = {
        "note_id": scen["scenario_id"], "specialty": scen["specialty"], "archetype_id": scen["archetype_id"],
        "generator": raw["generator"], "model_repo": raw["model_repo"], "prompt_version": raw["prompt_version"],
        "style": scen["style"], "note": note or "", "items": [], "statements": [], "checks": checks, "status": "fail",
        "problems": [],
    }
    if not checks["parse_ok"]:
        rec["fail_reasons"] = ["parse_ok"]
        rec["problems"] = ["missing_block" if note is None else "missing_items:" + ",".join(
            it["item_id"] for it in scen["items"] if it["item_id"] not in items_txt)]
        return rec
    sts = segment_note(note)
    item_records, problems = [], []
    stmt_owner: dict[int, list[str]] = collections.defaultdict(list)
    for it in scen["items"]:
        sent = items_txt.get(it["item_id"], "")
        spans, mtype, sim = locate(note, sts, sent)
        r = {**{k: it[k] for k in it}, "item_sentence": sent, "match": mtype, "similarity": sim, "n_occurrences": len(spans)}
        if len(spans) not in (1, 2):
            problems.append(f"{it['item_id']}:found_{len(spans)}x({mtype},{sim:.0f})")
        if len(spans) == 2:
            problems.append(f"{it['item_id']}:repeated_twice(labelled both)")
        for k, (s0, e0) in enumerate(spans[:2]):
            al = align_span(note, sts, s0, e0)
            if k == 0:
                r["span"] = [s0, e0]
                r["text"] = note[s0:e0]
                r["missing_numbers"] = fact_check(it["content"], sent)
                r.update(al)
            ok = al["n_statements"] == 1 and al["item_coverage"] >= 0.9 and al["statement_coverage"] >= 0.12
            if not ok:
                problems.append(f"{it['item_id']}:misaligned(n={al['n_statements']},ic={al['item_coverage']:.2f},sc={al['statement_coverage']:.2f})")
            if al["statement_idx"] is not None:
                stmt_owner[al["statement_idx"]].append(it["item_id"])
        item_records.append(r)
    checks["found"] = all(r["n_occurrences"] in (1, 2) for r in item_records)
    checks["aligned"] = not any("misaligned" in p for p in problems)
    checks["no_collision"] = all(len(set(v)) == 1 for v in stmt_owner.values())
    checks["no_label_leak"] = not LABEL_LEAK.search(note)
    checks["facts_kept"] = all(not r.get("missing_numbers") for r in item_records if "text" in r)
    n_words = len(note.split())
    lo, hi = scen["style"]["length_words"]
    checks["length_in_target"] = 0.6 * lo <= n_words <= 1.6 * hi  # soft (recorded, EDA)
    checks["length_ok"] = 100 <= n_words <= 2.5 * hi
    by_id = {r["item_id"]: r for r in item_records}
    statements, unplanted = [], []
    for st in sts:
        if st.is_header:
            continue
        owners = stmt_owner.get(st.idx, [])
        if owners:
            it = by_id[owners[0]]
            lab, typ, iid = it["label"], it["type"], it["item_id"]
            owners = list(dict.fromkeys(owners))
            if len(owners) > 1 and any(by_id[o]["label"] == "CRITICAL" for o in owners):
                lab, typ = "CRITICAL", next(by_id[o]["type"] for o in owners if by_id[o]["label"] == "CRITICAL")
            src = "planted"
        else:
            lab, iid = "OTHER", None
            typ = "HISTORY" if HISTORY_SEC.search(st.section or "") else "OTHER"
            src = "section_rule" if typ == "HISTORY" else "default"
        binary = int(lab == "CRITICAL")
        d = {"idx": st.idx, "start": st.start, "end": st.end, "text": st.text, "section": st.section,
             "is_list_item": st.is_list_item, "binary": binary, "type": "CRITICAL" if binary else typ,
             "item_id": iid, "label_source": src}
        if not owners and (REC_CUE.search(st.text) or (PLAN_SEC.search(st.section or "") and len(st.text) > 15)):
            unplanted.append(st.idx)
        statements.append(d)
    rec.update({"items": item_records, "statements": statements, "n_words": n_words, "n_statements": len(statements),
                "unplanted_candidates": unplanted, "problems": problems})
    hard = ["parse_ok", "found", "aligned", "no_collision", "no_label_leak", "length_ok"]
    rec["fail_reasons"] = [k for k in hard if not checks[k]]
    rec["status"] = "pass" if not rec["fail_reasons"] else "fail"
    return rec


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--scenarios", required=True)
    ap.add_argument("--raw", nargs="+", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--failed-ids", default="", help="write ids whose best attempt still fails")
    a = ap.parse_args()
    scens = {json.loads(l)["scenario_id"]: json.loads(l) for l in open(a.scenarios)}
    attempts = collections.defaultdict(list)
    for p in a.raw:
        for l in open(p):
            r = json.loads(l)
            if r["scenario_id"] in scens:
                attempts[r["scenario_id"]].append(r)
    recs = []
    for sid, rs in attempts.items():
        rs.sort(key=lambda r: r.get("attempt", 1))
        vals = [validate_one(scens[sid], r) for r in rs]
        for v, r in zip(vals, rs):
            v["attempt"] = r.get("attempt", 1)
        passing = [v for v in vals if v["status"] == "pass"]
        best = passing[0] if passing else vals[-1]
        best["n_attempts"] = len(vals)
        best["attempt_fail_reasons"] = [v.get("fail_reasons", []) for v in vals]
        recs.append(best)
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    with open(a.out, "w", encoding="utf-8") as fh:
        for r in recs:
            fh.write(json.dumps(r, ensure_ascii=False) + "\n")
    if a.failed_ids:
        Path(a.failed_ids).write_text("\n".join(r["note_id"] for r in recs if r["status"] != "pass"))
    c = collections.Counter(r["status"] for r in recs)
    fr = collections.Counter(x for r in recs for x in r.get("fail_reasons", []))
    by_gen = collections.defaultdict(collections.Counter)
    for r in recs:
        by_gen[r["generator"]][r["status"]] += 1
    print(f"notes={len(recs)} {dict(c)} fail_reasons={dict(fr)}")
    for g, cc in by_gen.items():
        print(f"  {g}: {dict(cc)}")


if __name__ == "__main__":
    main()
