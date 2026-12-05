#!/usr/bin/env python
"""Build the offline, single-file HTML tool for the team's own read of the SYNTHETIC QA sample.

The QA-DATA testing agent (an LLM) reviews a fixed sample of 60 final synthetic notes. This tool lets each team member
read part of the same sample: every statement shows its dataset label pre-filled (Enter = agree, 1-6 = correct it),
and every note gets a realism rating 1-5 and a free comment. The notes are split into two shares by list number
(odd # = share 1, even # = share 2); inside each share a "core" subset of --per-member notes, stratified by
split x generator, is the minimum reading. Compare the exports with
    PYTHONPATH=src .venv/bin/python -m consulttrace.eval.synthetic_human_read EXPORT.json [...]

Reads
  reviews/testing_agents/qa_synthetic_sample.json   sampled note ids, in order (scripts/sample_for_review.py --blind)
  data/synthetic/v1/notes_final.jsonl               note records: note_id, note, statements [idx, start, end, text,
                                                    section, binary, type, item_id, label_source], items, final_status
  data/synthetic/v1/scenarios.jsonl                 split and archetype title per note (optional)
  docs/annotation_guidelines.md                     quick-reference panel (same as the real-note tool)
Writes
  annotation_tool/ConsultTrace_synthetic_read_v2.html  all data embedded as JSON; no network, no external libraries

Generator and split are used only to stratify the core subsets; the page does not show them (unbiased realism rating).
Styles, the guideline renderer and the note-layout parser are imported from build_annotation_tool.py (same look).

Usage:
  .venv/bin/python scripts/build_synthetic_read_tool.py [--sample PATH] [--notes PATH] [--scenarios PATH]
      [--out PATH] [--per-member 15]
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

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.dont_write_bytecode = True  # keep scripts/ free of __pycache__
import build_annotation_tool as bat  # noqa: E402

ROOT = bat.ROOT
SAMPLE_FILE = ROOT / "reviews" / "testing_agents" / "qa_synthetic_sample.json"
NOTES_FILE = ROOT / "data" / "synthetic" / "v1" / "notes_final.jsonl"
SCEN_FILE = ROOT / "data" / "synthetic" / "v1" / "scenarios.jsonl"
OUT_FILE = ROOT / "annotation_tool" / "ConsultTrace_synthetic_read_v2.html"  # tool 2.0; the v1 file is archived
TOOL_VERSION = "2.0"  # v2 (2026-12-01): per-note flags clinical_error / contradiction
LABELS, SUBTYPES = bat.LABELS, bat.SUBTYPES
HEADER_LIKE = re.compile(r"[A-Za-z][A-Za-z0-9 /&,()'+-]{1,68}")


def rel(p: Path) -> str:
    p = p.resolve()
    return p.relative_to(ROOT).as_posix() if p.is_relative_to(ROOT) else p.as_posix()  # v2: forward slashes on every OS


def load_sample(path: Path) -> list[str]:
    if not path.exists():
        sys.exit(f"{path} not found. It is written by `scripts/sample_for_review.py --blind` once the synthetic data "
                 f"are final; for a test build pass --sample and --notes.")
    obj = json.loads(path.read_text(encoding="utf-8"))
    ids = obj.get("note_ids") if isinstance(obj, dict) else obj
    if not isinstance(ids, list) or not ids or not all(isinstance(i, str) for i in ids):
        sys.exit(f"{path}: expected a JSON list of note ids")
    if len(set(ids)) != len(ids):
        sys.exit(f"{path}: duplicate note ids")
    return ids


def load_notes(path: Path, ids: list[str]) -> tuple[dict[str, dict], list[str]]:
    if not path.exists():
        sys.exit(f"{path} not found (the final synthetic notes). For a test build pass --notes.")
    want, out, warnings = set(ids), {}, []
    with open(path, encoding="utf-8") as fh:
        for line in fh:
            if line.strip():
                r = json.loads(line)
                if r.get("note_id") in want:
                    out[r["note_id"]] = r
    missing = [i for i in ids if i not in out]
    if missing:
        sys.exit(f"{len(missing)} sampled notes are not in {path}: {missing[:5]}")
    bad = [i for i in ids if out[i].get("final_status", "keep") != "keep"]
    if bad:
        warnings.append(f"{len(bad)} sampled notes are not final_status 'keep': {bad[:5]}")
    return out, warnings


def dataset_label(st: dict, items: dict) -> dict:
    """{l, st?, src, item?, kb?, v1?} for one statement of a final synthetic note."""
    lab = "CRITICAL" if st.get("binary") else st.get("type")
    if lab not in LABELS:
        raise ValueError(f"statement {st.get('idx')}: label {lab!r} is not one of {LABELS}")
    d: dict = {"l": lab, "src": st.get("label_source") or "default"}
    it = items.get(st.get("item_id")) if st.get("item_id") else None
    if it:
        d["item"] = it["item_id"]
        if lab == "CRITICAL" and it.get("type") in SUBTYPES:
            d["st"] = it["type"]
        if d["src"] == "kb_correction_v1":
            d["kb"] = str(it.get("kb_correction") or "")
            v1 = "CRITICAL" if st.get("binary_v1") else st.get("type_v1")
            if v1 in LABELS:
                d["v1"] = v1
    return d


def stratified_core(notes: list[dict], k: int, share: int = 1) -> set[str]:
    """Deterministic subset of k notes, proportional to the split x generator strata (largest remainder; exact ties go
    to different strata in the two shares)."""
    if k >= len(notes):
        return {n["id"] for n in notes}
    strata = collections.Counter(n["stratum"] for n in notes)
    raw = {s: k * c / len(notes) for s, c in strata.items()}
    quota = {s: int(v) for s, v in raw.items()}
    names = sorted(raw, reverse=share == 2)
    for s in sorted(names, key=lambda s: -(raw[s] - quota[s]))[:k - sum(quota.values())]:
        quota[s] += 1
    order = sorted(notes, key=lambda n: hashlib.sha1(f"consulttrace-synthread:{n['id']}".encode()).hexdigest())
    chosen = set()
    for n in order:
        if quota[n["stratum"]] > 0:
            chosen.add(n["id"])
            quota[n["stratum"]] -= 1
    return chosen


def gap_rows(gap: str) -> tuple[list[list[str]], str]:
    rows, marker = bat.parse_gap(gap)
    # synthetic notes often write headers without a colon: a short line without end punctuation is a header
    return [["h", r[1]] if r[0] == "t" and HEADER_LIKE.fullmatch(r[1]) else r for r in rows], marker


def build_records(ids: list[str], recs: dict[str, dict], scen: dict[str, dict], per_member: int):
    out_notes, out_st = [], []
    for k, nid in enumerate(ids):
        r, sc = recs[nid], scen.get(nid, {})
        text = r["note"]
        items = {it["item_id"]: it for it in r.get("items", [])}
        rows: list = []
        prev, i0 = 0, len(out_st)
        for s in sorted(r["statements"], key=lambda x: x["start"]):
            gr, marker = gap_rows(text[prev:s["start"]])
            rows.extend(gr)
            sec = s.get("section") or ""
            rec = {"id": f"{nid}#{s['idx']}", "n": k, "x": s["idx"], "s": s["start"], "e": s["end"], "sec": sec,
                   "ds": dataset_label(s, items)}
            if prev == 0 or "\n" in text[prev:s["start"]]:
                rec["p"] = 1
            if marker:
                rec["mk"] = marker
            if bat.REL_SECTION.search(sec):
                rec["rs"] = 1
            rows.append(len(out_st))
            out_st.append(rec)
            prev = s["end"]
        rows.extend(gap_rows(text[prev:])[0])
        spec = sc.get("specialty_display") or str(r.get("specialty") or sc.get("specialty") or "").replace("_", " ")
        title = sc.get("archetype_title") or str(r.get("archetype_id") or nid).split(".")[-1].replace("_", " ")
        out_notes.append({"id": nid, "num": k + 1, "name": title[:1].upper() + title[1:], "spec": spec.capitalize()
                          if spec.islower() else spec, "text": text, "rows": rows, "i0": i0, "k": len(out_st) - i0,
                          "share": 1 if (k + 1) % 2 else 2, "stratum": f"{sc.get('split', '?')} · {r.get('generator', '?')}",
                          "ncrit": sum(1 for x in out_st[i0:] if x["ds"]["l"] == "CRITICAL")})
    for share in (1, 2):
        core = stratified_core([n for n in out_notes if n["share"] == share], per_member, share)
        for n in out_notes:
            if n["share"] == share:
                n["core"] = int(n["id"] in core)
    return out_notes, out_st


def self_check(path: Path, ids: list[str], recs: dict[str, dict]) -> int:
    page = path.read_text(encoding="utf-8")
    m = re.search(r'<script type="application/json" id="ct-data">(.*?)</script>', page, re.S)
    assert m, "embedded data block not found"
    data = json.loads(m.group(1))
    assert [n["id"] for n in data["notes"]] == ids, "note ids/order differ from the sample"
    want = {f"{nid}#{s['idx']}": s["text"] for nid in ids for s in recs[nid]["statements"]}
    got = [s["id"] for s in data["st"]]
    assert len(got) == len(set(got)) == len(want) and set(got) == set(want), "statement ids differ from the notes"
    for s in data["st"]:
        assert data["notes"][s["n"]]["text"][s["s"]:s["e"]] == want[s["id"]], f"offset mismatch {s['id']}"
        assert s["ds"]["l"] in LABELS, f"bad dataset label {s['id']}"
    in_rows = sorted(r for n in data["notes"] for r in n["rows"] if isinstance(r, int))
    assert in_rows == list(range(len(got))), "every statement must be rendered exactly once"
    assert {n["share"] for n in data["notes"]} <= {1, 2} and all("stratum" not in n for n in data["notes"])
    assert not re.search(r"""(?:src|href)\s*=\s*["']?\s*(?:https?:)?//""", page, re.I), "external resource found"
    assert "@import" not in page and "<link" not in page.lower(), "external stylesheet found"
    size = path.stat().st_size
    assert size < bat.MAX_BYTES, f"file too large: {size:,} bytes"
    return size


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--sample", type=Path, default=SAMPLE_FILE, help="JSON list of note ids (default: %(default)s)")
    ap.add_argument("--notes", type=Path, default=NOTES_FILE, help="final notes JSONL (default: %(default)s)")
    ap.add_argument("--scenarios", type=Path, default=SCEN_FILE, help="scenarios JSONL (default: %(default)s)")
    ap.add_argument("--out", type=Path, default=OUT_FILE, help="output HTML (default: %(default)s)")
    ap.add_argument("--per-member", type=int, default=15, help="core notes per share (default: %(default)s)")
    args = ap.parse_args()

    ids = load_sample(args.sample)
    recs, warnings = load_notes(args.notes, ids)
    scen = {}
    if args.scenarios.exists():
        scen = {r["scenario_id"]: r for r in bat.read_jsonl(args.scenarios) if r["scenario_id"] in recs}
    else:
        warnings.append(f"{args.scenarios} not found: core subsets are stratified by generator only")
    out_notes, out_st = build_records(ids, recs, scen, args.per_member)
    guide_md = bat.GUIDE_FILE.read_text(encoding="utf-8")
    guide_html, _, guide_title = bat.build_guide(guide_md)
    core_mix = collections.Counter((n["share"], n["stratum"]) for n in out_notes if n["core"])
    for n in out_notes:
        del n["stratum"]

    version = hashlib.sha1(json.dumps([(s["id"], s["ds"]["l"]) for s in out_st]).encode()).hexdigest()[:10]
    data = {
        "meta": {"tool_version": TOOL_VERSION, "built_at": datetime.now().astimezone().isoformat(timespec="seconds"),
                 "data_version": version, "notes_file": rel(args.notes), "sample_file": rel(args.sample),
                 "n_notes": len(out_notes), "n_statements": len(out_st), "per_member": args.per_member,
                 "names": bat.TEAM, "guidelines": guide_title, "guidelines_version": bat.guide_version(guide_md),
                 "dataset_counts": dict(collections.Counter(s["ds"]["l"] for s in out_st))},
        "labels": LABELS, "notes": out_notes, "st": out_st,
    }
    gv = data["meta"]["guidelines_version"]
    page = TEMPLATE.replace("/*@@CSS@@*/", bat.CSS + CSS_EXTRA).replace("<!--@@BODY@@-->", BODY)
    page = page.replace("/*@@JS@@*/", JS).replace("@@GUIDE@@", guide_html)
    page = page.replace("@@GUIDE_TITLE@@", html.escape(guide_title + (f" · rules up to {gv}" if gv and gv not in guide_title else "")))
    page = page.replace("@@DATA@@", bat.embed_json(data))
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(page, encoding="utf-8")
    size = self_check(args.out, ids, recs)

    print(f"notes {len(out_notes)} | statements {len(out_st):,} | dataset labels {data['meta']['dataset_counts']}")
    for share in (1, 2):
        sn = [n for n in out_notes if n["share"] == share]
        mix = ", ".join(f"{s} {c}" for (sh, s), c in sorted(core_mix.items()) if sh == share)
        print(f"share {share} ({'odd' if share == 1 else 'even'} #): {len(sn)} notes, "
              f"{sum(n['k'] for n in sn):,} statements | core {sum(n['core'] for n in sn)}: {mix}")
    for w in warnings:
        print("WARNING", w)
    print(f"wrote {args.out} ({size / 1024:,.0f} KB) — embedded JSON validated")
    return 0


# ----------------------------------------------------------------------------------------------------------------
# page: CSS and markup follow build_annotation_tool.py (its CSS is reused verbatim)
# ----------------------------------------------------------------------------------------------------------------
TEMPLATE = """<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<meta name="color-scheme" content="light">
<title>ConsultTrace · synthetic-note read</title>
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

CSS_EXTRA = r"""
/* ---------- synthetic read additions ---------- */
.ni-core{color:var(--pen);border:1px solid #BFCBF0;border-radius:3px;padding:0 3px}
.ni-share{color:var(--ink-3)}
.ni-r{font:600 10.5px var(--f-mono);color:var(--pen);white-space:nowrap}
.ni-r.no{color:var(--ink-4);font-weight:500}
.rate{margin:26px 22px 6px var(--text-x);padding:16px 18px 14px;border:1px solid var(--rule-2);border-radius:6px;background:var(--paper-2)}
.rate h3{display:flex;align-items:center;gap:10px;font:600 10.5px/1.3 var(--f-mono);letter-spacing:.12em;text-transform:uppercase;color:var(--ink-2);margin:0 0 8px}
.rate h3::after{content:"";flex:1;height:1px;background:var(--rule)}
.rate p{margin:0 0 10px;color:var(--ink-2);font-size:12.5px}
.rate-btns{display:flex;flex-wrap:wrap;gap:6px;margin:0 0 14px}
.rate-btns button{display:grid;gap:4px;text-align:left;white-space:normal;line-height:1.25;width:128px;padding:8px 10px}
.rate-btns button b{font:600 16px/1 var(--f-mono)}
.rate-btns button span{font-size:11.5px;color:var(--ink-2)}
.rate-btns button.on{background:var(--pen);border-color:var(--pen);color:#fff}
.rate-btns button.on span{color:#E9EEFC}
.rate label{display:block;font-weight:600;margin:0 0 5px}
.flag-row{display:flex;align-items:center;justify-content:space-between;gap:10px;margin:0 0 8px;font-size:12.5px;color:var(--ink-2)}
.yn{display:flex;gap:6px;flex:none}
.yn button{padding:4px 14px}
.yn button.on{background:var(--pen);border-color:var(--pen);color:#fff}
.rate textarea{width:100%;min-height:68px;padding:8px 10px;border:1px solid var(--rule-2);border-radius:6px;font:13px/1.45 var(--f-ui);resize:vertical;background:var(--paper)}
.bdg.fix{color:var(--warn);border-color:var(--warn-line);background:var(--warn-wash)}
.rtag{font:600 11px var(--f-mono);color:var(--pen)}
.rtag.no{color:var(--warn)}
@media print{.rate textarea{border:0;padding:0;min-height:0}}
"""

BODY = r"""
<noscript><p style="padding:24px;font:16px sans-serif">This tool needs JavaScript. Open it in Chrome or Safari with JavaScript enabled.</p></noscript>
<div id="app" data-mode="review">
  <header id="topbar">
    <button id="listToggle" class="ghost icon" type="button" aria-label="Show the note list" title="Notes">☰</button>
    <div class="brand"><span class="wm">ConsultTrace</span><span class="wm-sub">Synthetic read</span></div>
    <nav class="tabs" role="tablist" aria-label="View">
      <button type="button" role="tab" id="tabNotes" aria-selected="true">Notes</button>
      <button type="button" role="tab" id="tabSummary" aria-selected="false">Summary</button>
    </nav>
    <div class="gprog" title="Notes complete (every statement checked and realism rated) in your list"><span class="bar"><i id="gBar"></i></span><span id="gTxt"></span></div>
    <span class="spacer"></span>
    <span id="saveState" class="save" role="status"></span>
    <button id="undoBtn" type="button" disabled title="Undo the last change (⌘Z / Ctrl+Z)">Undo</button>
    <button id="importBtn" type="button" title="Restore your work from a file made with Export">Import</button>
    <input type="file" id="importFile" accept=".json,application/json" hidden>
    <button id="exportBtn" type="button" class="primary" title="Download your labels and ratings as a JSON file">Export</button>
    <button id="guideBtn" type="button" aria-pressed="false" title="Guidelines quick reference (G)">Guidelines</button>
    <button id="helpBtn" type="button" class="icon" title="Keyboard shortcuts (?)" aria-label="Keyboard shortcuts">?</button>
    <button id="whoBtn" type="button" class="who" title="Switch reader or share"></button>
  </header>
  <div id="banners"></div>
  <div id="body">
    <aside id="sidebar" aria-label="Notes">
      <div class="sb-head">
        <input id="searchIn" type="search" placeholder="Search #, id, topic, specialty" aria-label="Search notes" autocomplete="off">
        <select id="listFilter" aria-label="Which notes to list">
          <option value="mycore">My share · core notes</option>
          <option value="myshare">My share · all</option>
          <option value="all">All notes</option>
          <option value="s1">Share 1 (odd #)</option>
          <option value="s2">Share 2 (even #)</option>
          <option value="todo">Not finished</option>
          <option value="done">Finished</option>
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
          <label class="switch" id="filterLabel"><input type="checkbox" id="filterChk"> Decision-relevant only <kbd>F</kbd></label>
          <span class="tb-info" id="filterInfo"></span>
          <span class="spacer"></span>
          <button id="bulkBtn" type="button"></button>
        </div>
        <div id="scroller">
          <article class="paper" id="paper">
            <header class="nh" id="noteHead"></header>
            <div id="rows" role="listbox" aria-label="Statements"></div>
            <section class="rate" id="rateCard" aria-label="Your verdict on this note">
              <h3>Your verdict on this note</h3>
              <p>Realism: would a clinician believe a colleague wrote this consultation note? <kbd>⇧1</kbd>–<kbd>⇧5</kbd></p>
              <div class="rate-btns" id="rateBtns" role="group" aria-label="Realism rating"></div>
              <p>Two separate checks (answer both; they are not part of the realism score):</p>
              <div class="flag-row"><span>Clinical error or implausible management in this note?</span><span class="yn" id="ceBtns" role="group" aria-label="Clinical error"><button type="button" data-ce="yes">Yes</button><button type="button" data-ce="no">No</button></span></div>
              <div class="flag-row"><span>Internal contradiction (two statements that cannot both be true)?</span><span class="yn" id="icBtns" role="group" aria-label="Internal contradiction"><button type="button" data-ic="yes">Yes</button><button type="button" data-ic="no">No</button></span></div>
              <label for="cmtIn">Comment (optional): what gave it away, contradictions, clinical errors, statements cut in the wrong place</label>
              <textarea id="cmtIn" spellcheck="true" placeholder="e.g. too tidy; every recommendation has an explicit time; #14 contradicts #22"></textarea>
            </section>
          </article>
        </div>
        <div id="dock" aria-label="Selected statement">
          <div class="dk-ctx" id="dkCtx"></div>
          <div class="dk-ctl">
            <div class="dk-grp" id="dkLabels" role="group" aria-label="Label">
              <button type="button" class="lb f-crit" data-label="CRITICAL"><kbd>1</kbd>Critical</button>
              <button type="button" class="lb f-hist" data-label="HISTORY"><kbd>2</kbd>History</button>
              <button type="button" class="lb f-ro" data-label="RULED_OUT"><kbd>3</kbd>Ruled out</button>
              <button type="button" class="lb f-done" data-label="DONE_INPATIENT"><kbd>4</kbd>Done inpatient</button>
              <button type="button" class="lb f-plan" data-label="INPATIENT_PLAN"><kbd>5</kbd>Inpatient plan</button>
              <button type="button" class="lb f-oth" data-label="OTHER"><kbd>6</kbd>Other</button>
            </div>
            <div class="dk-grp">
              <button type="button" id="dkUnc" class="tg" aria-pressed="false"><kbd>U</kbd>Uncertain</button>
              <button type="button" id="dkReset" title="Back to the dataset label and not verified (Backspace)"><kbd>⌫</kbd>Reset</button>
              <button type="button" id="dkVerify" class="primary" title="Agree with this label and go to the next statement (Enter)"><kbd>↵</kbd>Agree &amp; next</button>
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
      <p class="gd-src">@@GUIDE_TITLE@@ · docs/annotation_guidelines.md, sections 1–8 (copied when this file was built). The same rules label the synthetic and the real notes.</p>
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
    <p class="eyebrow">ConsultTrace · synthetic notes · human read</p>
    <h1>Read the synthetic notes yourself</h1>
    <p class="lede" id="startLede"></p>
    <label class="field"><span>Your name</span><input id="nameIn" list="teamNames" required spellcheck="false" placeholder="e.g. David Levin"></label>
    <datalist id="teamNames"></datalist>
    <fieldset class="modes">
      <legend>Your share</legend>
      <label class="mode"><input type="radio" name="share" value="1" checked><span><b>Share 1 — odd #</b><small id="share1Txt"></small></span></label>
      <label class="mode"><input type="radio" name="share" value="2"><span><b>Share 2 — even #</b><small id="share2Txt"></small></span></label>
    </fieldset>
    <p id="resumeInfo" class="resume" aria-live="polite"></p>
    <div class="cover-actions">
      <button type="submit" id="startBtn" class="primary big">Start reading</button>
      <button type="button" id="startCancel" class="ghost" hidden>Back to my session</button>
    </div>
    <p class="fine" id="startFine"></p>
  </form>
</div>

<div id="help" class="overlay modal" hidden role="dialog" aria-modal="true" aria-labelledby="helpTitle">
  <div class="cover help-card">
    <h2 id="helpTitle">Keyboard shortcuts</h2>
    <table class="keys">
      <tr><td><kbd>Enter</kbd></td><td>Agree with the label shown and go to the next statement</td></tr>
      <tr><td><kbd>1</kbd>–<kbd>6</kbd></td><td>Correct the label: Critical, History, Ruled out, Done inpatient, Inpatient plan, Other</td></tr>
      <tr><td><kbd>U</kbd></td><td>Flag / unflag uncertain (the text does not settle it)</td></tr>
      <tr><td><kbd>↓</kbd><kbd>↑</kbd> or <kbd>J</kbd><kbd>K</kbd></td><td>Next / previous statement (nothing is verified)</td></tr>
      <tr><td><kbd>→</kbd><kbd>←</kbd></td><td>Next / previous note in the list</td></tr>
      <tr><td><kbd>N</kbd></td><td>Jump to the next unchecked statement</td></tr>
      <tr><td><kbd>⇧</kbd>+<kbd>1</kbd>–<kbd>5</kbd></td><td>Realism rating of the open note</td></tr>
      <tr><td><kbd>⌫</kbd></td><td>Reset the statement to the dataset label, not verified</td></tr>
      <tr><td><kbd>F</kbd></td><td>Decision-relevant statements only, on / off</td></tr>
      <tr><td><kbd>G</kbd></td><td>Guidelines panel, show / hide</td></tr>
      <tr><td><kbd>⌘</kbd>/<kbd>Ctrl</kbd>+<kbd>Z</kbd></td><td>Undo a label change (also bulk actions)</td></tr>
      <tr><td><kbd>?</kbd> · <kbd>Esc</kbd></td><td>Open / close this list</td></tr>
    </table>
    <p>Dashed flags show the dataset label nobody has checked yet; solid flags with a blue tick are checked by you. A note is finished when every statement is checked and it has a realism rating.</p>
    <button type="button" id="helpClose" class="primary">Close</button>
  </div>
</div>
<div id="toast" role="status" aria-live="polite"></div>
"""

JS = r"""
(() => {
'use strict';
/* ================= data ================= */
const DATA = JSON.parse(document.getElementById('ct-data').textContent);
const META = DATA.meta, NOTES = DATA.notes, ST = DATA.st, LABELS = DATA.labels;
const CLS = {CRITICAL: 'crit', HISTORY: 'hist', RULED_OUT: 'ro', DONE_INPATIENT: 'done', INPATIENT_PLAN: 'plan', OTHER: 'oth'};
const NICE = {CRITICAL: 'Critical', HISTORY: 'History', RULED_OUT: 'Ruled out', DONE_INPATIENT: 'Done inpatient', INPATIENT_PLAN: 'Inpatient plan', OTHER: 'Other'};
const NICE_SUB = {MED_START: 'Med start', MED_CHANGE: 'Med change', FOLLOW_UP_TEST: 'Follow-up test', FOLLOW_UP_VISIT: 'Follow-up visit', MONITORING: 'Monitoring', RESTRICTION: 'Restriction'};
const REALISM = [[1, 'Clearly artificial'], [2, 'Unconvincing'], [3, 'Plausible, with flaws'], [4, 'Convincing'], [5, 'Could be a real note']];
const PLAIN = new Set(['OTHER', 'HISTORY']);
const ID = new Map(ST.map((s, i) => [s.id, i]));
const NID = new Map(NOTES.map((n, k) => [n.id, k]));
const LS = 'consulttrace.synthread.v1';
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
const when = iso => (iso ? new Date(iso).toLocaleString('en-GB', {day: 'numeric', month: 'short', hour: '2-digit', minute: '2-digit'}) : '');
const num2 = n => String(n).padStart(2, '0');
function hashStr(s) { let h = 2166136261; for (let i = 0; i < s.length; i++) { h ^= s.charCodeAt(i); h = Math.imul(h, 16777619); } return (h >>> 0).toString(36); }
function slug(s) {
  const t = String(s || '').trim();
  const b = t.toLowerCase().normalize('NFKD').replace(/[^a-z0-9]+/g, '-').replace(/^-+|-+$/g, '');
  return b || (t ? 'u' + hashStr(t) : 'anonymous');
}
function chip(l, st) {
  if (!l) return '<span class="chip f-none">—</span>';
  return `<span class="chip f-${CLS[l]}">${esc(NICE[l])}${l === 'CRITICAL' && st ? `<small>· ${esc(NICE_SUB[st] || st)}</small>` : ''}</span>`;
}
function srcText(d) {
  switch (d.src) {
    case 'planted': return `planted item ${d.item || ''}`;
    case 'kb_correction_v1': return `planted item ${d.item || ''}, relabelled by KB correction ${d.kb || ''}${d.v1 ? ' (was ' + NICE[d.v1] + ')' : ''}`;
    case 'audit': return 'relabelled by the cross-family audit (unplanted in-hospital order)';
    case 'section_rule': return 'section rule (unplanted sentence in a history section)';
    case 'default': return 'default (unplanted sentence)';
    default: return d.src || 'dataset';
  }
}

/* ================= state ================= */
let S = null;            // {annotator, share, entries:{sid:{l,u,v,t,pre}}, ratings:{note_id:{r,c}}, pos, filter, listFilter, guide, saved_at, exported_at}
let storageOK = true, saveTimer = null, toastTimer = null;
let curNote = 0, sel = null, VIS = [], LIST = [], tab = 'notes', undoStack = [];
const stateKey = name => `${LS}.${slug(name)}`;
function lsGet(k) { try { return localStorage.getItem(k); } catch (e) { storageOK = false; return null; } }
function lsSet(k, v) { try { localStorage.setItem(k, v); return true; } catch (e) { storageOK = false; return false; } }
function newState(name, share) {
  return {v: 1, annotator: name, share, entries: {}, ratings: {}, pos: {note: null, sel: {}}, filter: false,
    listFilter: 'mycore', guide: false, created_at: new Date().toISOString(), saved_at: null, exported_at: null};
}
function cur(i) {
  const e = S.entries[ST[i].id];
  return e || {l: ST[i].ds.l, u: false, v: false};
}
const isChanged = (i, c) => !!c.l && c.l !== ST[i].ds.l;
const isStale = (i, e) => !!(e && e.pre) && e.pre !== ST[i].ds.l;
const rating = n => S.ratings[NOTES[n].id] || {r: null, c: '', ce: null, ic: null};
function noteStats(n) {
  const note = NOTES[n];
  let v = 0, ch = 0;
  for (let i = note.i0; i < note.i0 + note.k; i++) { const e = S.entries[ST[i].id]; if (e) { v++; if (isChanged(i, e)) ch++; } }
  const r = rating(n).r;
  return {v, ch, k: note.k, r, done: v === note.k && !!r};
}
const inShare = n => String(NOTES[n].share) === String(S.share);
function isRelevant(i) {
  const s = ST[i], c = cur(i);
  return !!(s.rs || !PLAIN.has(s.ds.l) || (c.l && !PLAIN.has(c.l)) || c.u);
}
function sanitize() {
  const out = {}, rt = {};
  for (const [sid, e] of Object.entries(S.entries || {})) {
    if (!ID.has(sid) || !e || !LABELS.includes(e.l)) continue;
    const x = {l: e.l, u: !!e.u, v: true, t: e.t || 0};
    if (LABELS.includes(e.pre)) x.pre = e.pre;
    out[sid] = x;
  }
  for (const [nid, r] of Object.entries(S.ratings || {})) {
    if (!NID.has(nid) || !r) continue;
    const v = Number(r.r);
    rt[nid] = {r: v >= 1 && v <= 5 ? Math.round(v) : null, c: String(r.c || '')};
  }
  S.entries = out;
  S.ratings = rt;
  if (S.share !== '1' && S.share !== '2') S.share = '1';
  if (!S.pos || typeof S.pos !== 'object') S.pos = {note: null, sel: {}};
  if (!S.pos.sel || typeof S.pos.sel !== 'object') S.pos.sel = {};
}

/* ================= changes & undo ================= */
function change(i, patch) {
  const sid = ST[i].id, before = S.entries[sid], c = cur(i);
  const e = Object.assign({l: c.l, u: !!c.u}, patch, {v: true, t: Date.now(), pre: ST[i].ds.l});
  e.u = !!e.u;
  if (before && before.l === e.l && !!before.u === e.u) return null;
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
  const n = commit(NICE[label], [change(i, {l: label})]);
  if (n && label !== ST[i].ds.l) toast(`Changed: dataset ${NICE[ST[i].ds.l]} → yours ${NICE[label]}`, 2000);
}
function toggleUnc(i) { const c = cur(i); commit(c.u ? 'Uncertain flag removed' : 'Flagged uncertain', [change(i, {u: !c.u})]); }
function resetStmt(i) {
  const sid = ST[i].id, before = S.entries[sid];
  if (!before) { toast('Already showing the dataset label (not checked)'); return; }
  delete S.entries[sid];
  commit('Reset to the dataset label', [{sid, before}]);
}
function verifyAndNext() {
  if (sel == null) { moveSel(1); return; }
  if (!cur(sel).v) commit('Agreed', [change(sel, {})]);
  if (!moveSel(1, true)) { const st = noteStats(curNote); if (st.v === st.k && !st.r) focusRating(); }
}
function bulkSet() {
  const note = NOTES[curNote], out = [];
  let skipped = 0;
  for (let i = note.i0; i < note.i0 + note.k; i++) {
    const c = cur(i);
    if (c.v || !PLAIN.has(c.l) || c.u) continue;
    if (ST[i].rs) skipped++; else out.push(i);
  }
  return {out, skipped};
}
function bulkApply() {
  const {out, skipped} = bulkSet();
  if (!out.length) { toast('No unchecked OTHER/HISTORY statements outside plan sections left in this note'); return; }
  commit(`Agreed with ${plural(out.length, 'OTHER/HISTORY statement')}`, out.map(i => change(i, {})));
  toast(`Agreed with ${plural(out.length, 'statement')}` + (skipped ? ` · ${skipped} in plan / recommendation sections left for you` : '') + ' · Undo: ⌘Z / Ctrl+Z', 4200);
}
function setRealism(n, r) {
  const id = NOTES[n].id, old = rating(n);
  S.ratings[id] = Object.assign({}, old, {r: old.r === r ? null : r, c: old.c || ''});
  afterRating(n);
  toast(S.ratings[id].r ? `Realism ${r} — ${REALISM[r - 1][1]}` : 'Realism rating cleared', 1600);
}
function setComment(n, text) {
  const id = NOTES[n].id, old = rating(n);
  S.ratings[id] = Object.assign({}, old, {c: text});
  scheduleSave();
}
function setFlag(n, key, val) {
  const id = NOTES[n].id, old = rating(n);
  S.ratings[id] = Object.assign({}, old, {[key]: old[key] === val ? null : val});
  afterRating(n);
  const what = key === 'ce' ? 'Clinical error' : 'Internal contradiction';
  toast(S.ratings[id][key] ? `${what}: ${S.ratings[id][key]}` : `${what}: not answered`, 1400);
}
function focusRating() {
  const card = $('rateCard');
  if (card) { card.scrollIntoView({block: 'center', behavior: 'smooth'}); toast('All statements checked — rate the realism of this note (⇧1–⇧5) and add a comment', 3600); }
}
"""

JS += r"""
/* ================= rendering: note list ================= */
function listPass(n, q, f) {
  const note = NOTES[n];
  if (q && !`#${note.num} ${note.id} ${note.name} ${note.spec}`.toLowerCase().includes(q)) return false;
  switch (f) {
    case 'mycore': return inShare(n) && !!note.core;
    case 'myshare': return inShare(n);
    case 's1': return note.share === 1;
    case 's2': return note.share === 2;
    case 'todo': return !noteStats(n).done;
    case 'done': return noteStats(n).done;
    default: return true;
  }
}
function noteItemHTML(n) {
  const note = NOTES[n], st = noteStats(n);
  return `<button type="button" class="ni${n === curNote ? ' on' : ''}${st.done ? ' done' : ''}" data-n="${n}" role="option" aria-selected="${n === curNote}">`
    + `<span class="ni-top"><span class="ni-num">${num2(note.num)}</span><span>${esc(note.id)}</span>`
    + (note.core ? '<span class="ni-core" title="Core note of its share: read these first">core</span>' : '')
    + `<span class="ni-split ni-share">share ${note.share}</span></span>`
    + `<span class="ni-name" title="${esc(note.name)}">${esc(note.name)}</span>`
    + `<span class="ni-meta"><span class="ni-spec">${esc(note.spec)}</span>`
    + `<span class="ni-r${st.r ? '' : ' no'}" title="Realism rating">${st.r ? 'R' + st.r : 'R–'}</span>`
    + `<span class="ni-count">${st.done ? '✓ ' : ''}${st.v}/${note.k}</span></span>`
    + `<span class="bar"><i style="width:${pct(st.v, note.k)}%"></i></span></button>`;
}
function renderNoteList() {
  const q = $('searchIn').value.trim().toLowerCase(), f = $('listFilter').value, html = [];
  LIST = [];
  for (let n = 0; n < NOTES.length; n++) if (listPass(n, q, f)) { LIST.push(n); html.push(noteItemHTML(n)); }
  $('noteList').innerHTML = html.join('') || '<p class="empty">No notes match. Clear the search or choose “All notes”.</p>';
  $('listCount').textContent = `${LIST.length} of ${NOTES.length} notes`;
}
function updateNoteItem(n) { const el = $('noteList').querySelector(`[data-n="${n}"]`); if (el) el.outerHTML = noteItemHTML(n); }

/* ================= rendering: note ================= */
function renderNoteHead() {
  const note = NOTES[curNote], st = noteStats(curNote);
  $('noteHead').innerHTML = `<div class="nh-num" aria-hidden="true">${num2(note.num)}</div>`
    + `<div class="nh-print">ConsultTrace synthetic read · ${esc(S.annotator)} · printed ${esc(when(new Date().toISOString()))}</div>`
    + `<div class="nh-eyebrow"><span>#${note.num} of ${NOTES.length}</span><span>${esc(note.id)}</span><span>${esc(note.spec)}</span>`
    + `<span>share ${note.share}${note.core ? ' · core' : ''}</span><span>${plural(note.ncrit, 'CRITICAL statement')} in the dataset</span></div>`
    + `<h2 class="nh-title">${esc(note.name)}</h2>`
    + `<div class="nh-prog"><span class="bar"><i style="width:${pct(st.v, note.k)}%"></i></span><span class="mono">${st.v} / ${note.k} checked</span>`
    + (st.r ? `<span class="rtag">Realism ${st.r}/5</span>` : '<span class="rtag no">Realism not rated</span>')
    + (st.done ? '<span class="done-tag">✓ Note finished</span>' : '')
    + (st.ch ? `<span>${plural(st.ch, 'label')} changed from the dataset</span>` : '') + '</div>';
}
function rowHTML(i) {
  const s = ST[i], c = cur(i), e = S.entries[s.id], b = [];
  if (c.u) b.push('<span class="bdg unc" title="Flagged uncertain">uncertain</span>');
  if (e && isChanged(i, c)) b.push(`<span class="was" title="Dataset label: ${esc(NICE[s.ds.l])}">was <s>${esc(NICE[s.ds.l])}</s></span>`);
  if (s.ds.src === 'kb_correction_v1') b.push(`<span class="bdg fix" title="${esc('Dataset label set by a KB correction after generation — ' + srcText(s.ds))}">KB fix${s.ds.kb ? ' ' + esc(s.ds.kb) : ''}</span>`);
  if (s.ds.src === 'audit') b.push(`<span class="bdg fix" title="${esc(srcText(s.ds))}">audit</span>`);
  if (e && isStale(i, e)) b.push(`<span class="bdg stale" title="${esc('The dataset label changed after you checked this statement. Then: ' + e.pre + ' · now: ' + s.ds.l)}">dataset updated</span>`);
  const sub = c.l === 'CRITICAL' && s.ds.l === 'CRITICAL' && s.ds.st ? `<span class="fs">${esc(NICE_SUB[s.ds.st] || s.ds.st)}</span>` : '';
  const title = `Dataset: ${NICE[s.ds.l]}${s.ds.st ? ' · ' + (NICE_SUB[s.ds.st] || s.ds.st) : ''} — ${srcText(s.ds)}\n${c.v ? 'Checked by you' + (isChanged(i, c) ? ': ' + NICE[c.l] : '') : 'Not checked yet'}`;
  return `<div class="row${c.v ? ' is-v' : ''}${s.p ? ' np' : ''}${i === sel ? ' is-sel' : ''}" id="r${i}" data-i="${i}" role="option" aria-selected="${i === sel}">`
    + `<div class="flag f-${CLS[c.l]} ${c.v ? 'inked' : 'pencil'}" title="${esc(title)}"><span>${esc(NICE[c.l])}</span>${sub}</div>`
    + `<div class="tick" title="${c.v ? 'Checked' : 'Not checked'}">${c.v ? TICK : '<span class="ring"></span>'}</div>`
    + `<div class="mk">${esc(s.mk || '')}</div><div class="tx">${esc(textOf(i))}</div><div class="bd">${b.join('')}</div></div>`;
}
function refreshRow(i) { const el = $('r' + i); if (el) el.outerHTML = rowHTML(i); }
function computeVIS() {
  const note = NOTES[curNote];
  VIS = [];
  for (let i = note.i0; i < note.i0 + note.k; i++) if (!S.filter || isRelevant(i)) VIS.push(i);
}
function renderNote() {
  const note = NOTES[curNote], vis = new Set(VIS), out = [];
  let pending = [], lastWasStmt = false, hidden = 0;
  const block = r => `<div class="hd${r[0] === 't' ? ' t' : ''}">${esc(r[1])}</div>`;
  const gap = n => `<div class="hid">· · · ${plural(n, 'statement')} hidden by the filter</div>`;
  for (const r of note.rows) {
    if (Array.isArray(r)) { if (lastWasStmt) pending = []; pending.push(r); lastWasStmt = false; continue; }
    lastWasStmt = true;
    if (!vis.has(r)) { hidden++; continue; }
    if (hidden) { out.push(gap(hidden)); hidden = 0; }
    for (const h of pending) out.push(block(h));
    pending = [];
    out.push(rowHTML(r));
  }
  if (hidden) out.push(gap(hidden));
  if (!S.filter) for (const h of pending) out.push(block(h));
  if (!VIS.length) out.push('<div class="hid">No decision-relevant statements in this note. Press F to show all statements.</div>');
  $('rows').innerHTML = out.join('');
  if (sel != null) $('rows').setAttribute('aria-activedescendant', 'r' + sel);
  renderNoteHead();
  renderRateCard(true);
}
function renderRateCard(withText) {
  const r = rating(curNote);
  $('rateBtns').innerHTML = REALISM.map(([k, t]) => `<button type="button" data-r="${k}" class="${r.r === k ? 'on' : ''}" aria-pressed="${r.r === k}"><b>${k}</b><span>${esc(t)}</span></button>`).join('');
  for (const [key, el] of [['ce', 'ceBtns'], ['ic', 'icBtns']]) {
    for (const b of $(el).querySelectorAll('button')) {
      const on = r[key] === b.dataset[key];
      b.classList.toggle('on', on);
      b.setAttribute('aria-pressed', on);
    }
  }
  if (withText) $('cmtIn').value = r.c || '';
}
function renderToolbar() {
  if (!S) return;
  const note = NOTES[curNote], {out, skipped} = bulkSet(), btn = $('bulkBtn');
  $('filterInfo').textContent = S.filter ? `${VIS.length} of ${note.k} statements shown` : plural(note.k, 'statement');
  btn.textContent = `Agree with remaining OTHER/HISTORY (${out.length})`;
  btn.title = 'Marks every unchecked OTHER or HISTORY statement of this note as checked, including ones hidden by the filter — read them first. '
    + 'Statements in plan / recommendation / impression sections and uncertain ones are skipped' + (skipped ? ` (${skipped} here)` : '') + ': check those one by one. Undo with ⌘Z / Ctrl+Z.';
  btn.disabled = !out.length;
  $('filterLabel').title = 'Show only statements whose dataset label is not OTHER or HISTORY, statements in plan / recommendation / impression sections, and statements you labelled otherwise or flagged uncertain.';
}
function renderTop() {
  if (!S) return;
  const mine = NOTES.map((_, n) => n).filter(n => inShare(n) && NOTES[n].core);
  const done = mine.filter(n => noteStats(n).done).length;
  $('gBar').style.width = pct(done, mine.length) + '%';
  $('gTxt').textContent = `${done} / ${mine.length} core notes finished`;
  $('exportBtn').title = 'Download your labels and ratings as a JSON file' + (S.exported_at ? ` (last export ${when(S.exported_at)})` : ' (not exported yet)');
}
function updateUndo() {
  const u = undoStack[undoStack.length - 1], b = $('undoBtn');
  b.disabled = !u;
  b.title = u ? `Undo: ${u.desc} (⌘Z / Ctrl+Z)` : 'Nothing to undo';
}
function renderDock() {
  const on = sel != null && !!S;
  $('dock').classList.toggle('empty', !on);
  if (!on) { $('dkCtx').innerHTML = '<span>Select a statement — click it, or press ↓.</span>'; return; }
  const s = ST[sel], c = cur(sel);
  $('dkCtx').innerHTML = `<span class="sid">${esc(s.id)}</span><span class="sec">${esc(s.sec || 'No section')}</span>`
    + (c.v ? '<span class="vstate on">✓ checked</span>' : '<span class="vstate">not checked</span>')
    + `<span class="kv"><b>Dataset</b>${chip(s.ds.l, s.ds.st)}<span class="src">${esc(srcText(s.ds))}</span></span>`
    + (c.v && isChanged(sel, c) ? `<span class="kv"><b>Yours</b>${chip(c.l)}</span>` : '');
  $$('#dkLabels [data-label]').forEach(b => { const x = b.dataset.label === c.l; b.classList.toggle('on', x); b.setAttribute('aria-pressed', String(x)); });
  $('dkUnc').classList.toggle('on', !!c.u);
  $('dkUnc').setAttribute('aria-pressed', String(!!c.u));
  $('dkReset').disabled = !S.entries[s.id];
}

/* ================= navigation ================= */
function ensureVisible(el, center) {
  const sc = $('scroller'), r = el.getBoundingClientRect(), b = sc.getBoundingClientRect();
  const bottom = Math.min(b.bottom, $('dock').getBoundingClientRect().top) - 16;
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
function moveSel(d, quiet) {
  if (!VIS.length) { toast('Nothing to select in this view — press F to show all statements'); return false; }
  let p = VIS.indexOf(sel);
  if (p < 0) p = d > 0 ? -1 : VIS.length;
  const q = p + d;
  if (q < 0) { toast('First statement of this note'); return false; }
  if (q >= VIS.length) {
    const st = noteStats(curNote);
    if (!quiet || st.v < st.k || st.r) toast(st.done ? 'Note finished — press → for the next note' : st.v === st.k ? 'All statements checked — rate the realism below (⇧1–⇧5)' : 'End of the note — press N for the next unchecked statement');
    return false;
  }
  selectRow(VIS[q], true);
  return true;
}
function openNote(n, opt = {}) {
  if (n == null || n < 0 || n >= NOTES.length) return;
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
  if (st.v < st.k) { toast(`No unchecked statements in view — ${plural(st.k - st.v, 'more statement')} hidden by the filter. Press F.`, 4200); return; }
  if (!st.r) { focusRating(); return; }
  const pos = Math.max(0, LIST.indexOf(curNote));
  for (let d = 1; d <= LIST.length; d++) {
    const n = LIST[(pos + d) % LIST.length];
    if (n !== curNote && !noteStats(n).done) { openNote(n); toast(`Next unfinished note: #${NOTES[n].num}`); return; }
  }
  toast('Every note in the list is finished');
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
function afterRating(n) {
  updateNoteItem(n);
  if (n === curNote) { renderNoteHead(); renderRateCard(false); }
  renderTop();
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
  if (k === 'saved') el.textContent = 'Saved ' + new Date().toLocaleTimeString('en-GB', {hour: '2-digit', minute: '2-digit'});
  else {
    el.textContent = 'Not saved';
    setBanner('storage', '<b>Autosave is not working in this browser</b> (local storage is blocked or full). Export regularly so you don’t lose work.', 'warn');
  }
}
function scheduleSave() { if (!S) return; clearTimeout(saveTimer); saveTimer = setTimeout(saveNow, 350); }
function saveNow() {
  clearTimeout(saveTimer);
  saveTimer = null;
  if (!S) return;
  S.saved_at = new Date().toISOString();
  const ok = lsSet(stateKey(S.annotator), JSON.stringify(S)) && lsSet(LS + '.last', JSON.stringify({annotator: S.annotator, share: S.share}));
  setSaveState(ok ? 'saved' : 'error');
}
"""

JS += r"""
/* ================= summary ================= */
const card = (big, small) => `<div class="card"><b>${big}</b><span>${small}</span></div>`;
function matrixHTML(M) {
  let t = '<div class="tw"><table class="mx"><thead><tr><th class="corner">Dataset ↓ · yours →</th>'
    + LABELS.map(l => `<th>${chip(l)}</th>`).join('') + '<th class="corner">Total</th></tr></thead><tbody>';
  for (const a of LABELS) {
    let sum = 0;
    t += `<tr><th>${chip(a)}</th>`;
    for (const b of LABELS) { const x = M[a][b]; sum += x; t += `<td class="${a === b ? 'dg' : x ? 'hot' : 'z'}">${x}</td>`; }
    t += `<td class="tot">${sum}</td></tr>`;
  }
  return t + '</tbody></table></div>';
}
function stmtListHTML(list, max = 300) {
  const items = list.slice(0, max).map(i => {
    const s = ST[i], c = cur(i);
    return `<button type="button" class="cl" data-i="${i}"><span class="mono">${esc(s.id)}</span>`
      + `<span class="cl-pair">${chip(s.ds.l, s.ds.st)} → ${chip(c.l)}</span><span class="cl-tx">${esc(textOf(i))}</span></button>`;
  });
  if (list.length > max) items.push(`<p class="ok">… and ${fmt(list.length - max)} more.</p>`);
  return items.join('');
}
const noteLinks = list => list.map(n => `<button type="button" class="ghost" data-n="${n}">#${NOTES[n].num}</button>`).join(' ');
function renderSummary() {
  if (!S) return;
  const mine = NOTES.map((_, n) => n).filter(inShare), core = mine.filter(n => NOTES[n].core);
  let v = 0, ch = 0, binCh = 0, unc = 0, notesDone = 0, rated = 0, rsum = 0;
  const changed = [], notesWithChange = new Set(), dist = [0, 0, 0, 0, 0], M = {};
  LABELS.forEach(a => { M[a] = {}; LABELS.forEach(b => { M[a][b] = 0; }); });
  const doneNotes = [];
  NOTES.forEach((note, n) => {
    const st = noteStats(n);
    if (st.done) { notesDone++; doneNotes.push(n); }
    if (st.r) { rated++; rsum += st.r; dist[st.r - 1]++; }
  });
  for (let i = 0; i < ST.length; i++) {
    const c = cur(i), s = ST[i];
    if (!c.v) continue;
    v++;
    if (c.u) unc++;
    M[s.ds.l][c.l]++;
    if (isChanged(i, c)) { ch++; changed.push(i); notesWithChange.add(s.n); if ((c.l === 'CRITICAL') !== (s.ds.l === 'CRITICAL')) binCh++; }
  }
  const doneWithChange = doneNotes.filter(n => notesWithChange.has(n)).length;
  const coreTodo = core.filter(n => !noteStats(n).done), unrated = mine.filter(n => { const st = noteStats(n); return st.v === st.k && !st.r; });
  const h = [];
  h.push(`<h2>Summary</h2><p class="lede">${esc(S.annotator)} · share ${S.share} (${S.share === '1' ? 'odd' : 'even'} #) · `
    + (S.exported_at ? `last export ${esc(when(S.exported_at))}` : 'not exported yet') + '</p>');
  h.push('<div class="cards">'
    + card(`${core.filter(n => noteStats(n).done).length} / ${core.length}`, `core notes of share ${S.share} finished (${mine.filter(n => noteStats(n).done).length} / ${mine.length} of the whole share)`)
    + card(fmt(v), `statements checked (${fmt(unc)} flagged uncertain)`)
    + card(fmt(ch), `labels changed from the dataset (${fmt(binCh)} CRITICAL ↔ not)`)
    + card(rated ? (rsum / rated).toFixed(1) : '—', `mean realism over ${plural(rated, 'rated note')}`)
    + '</div>');
  h.push('<h3>Label errors you found</h3><div class="stats">'
    + `<div><b>${v ? (100 * ch / v).toFixed(1) + '%' : '—'}</b><span>of checked statements changed (6 labels)</span></div>`
    + `<div><b>${v ? (100 * binCh / v).toFixed(1) + '%' : '—'}</b><span>changed CRITICAL vs not</span></div>`
    + `<div><b>${doneNotes.length ? doneWithChange + ' / ' + doneNotes.length : '—'}</b><span>finished notes with at least one change</span></div></div>`
    + '<p class="ok">Confidence intervals and the comparison with the LLM QA agent: run <code>python -m consulttrace.eval.synthetic_human_read</code> on the exports.</p>');
  h.push('<h3>Realism ratings</h3><ul class="trans">' + REALISM.map(([k, t]) => `<li><b>${k}</b> ${esc(t)}: ${dist[k - 1]}</li>`).join('') + '</ul>');
  h.push('<h3>Still to do</h3>'
    + (coreTodo.length ? `<p><b>Core notes not finished (${coreTodo.length}):</b> ${noteLinks(coreTodo)}</p>` : '<p class="ok">All core notes of your share are finished — export now; continue with the rest of your share if you have time.</p>')
    + (unrated.length ? `<p><b>Checked but realism not rated (${unrated.length}):</b> ${noteLinks(unrated)}</p>` : ''));
  h.push(`<h3>Dataset label vs yours (${plural(v, 'checked statement')})</h3>` + matrixHTML(M));
  h.push(`<h3>Changed statements (${changed.length})</h3>` + (changed.length ? stmtListHTML(changed) : '<p class="ok">You have not changed any dataset label yet.</p>'));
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
  const labels = {}, notes = {};
  let nv = 0;
  for (let i = 0; i < ST.length; i++) {
    const c = cur(i);
    if (c.v) nv++;
    labels[ST[i].id] = {label: c.l, verified: !!c.v, changed_from_dataset: !!c.v && isChanged(i, c), uncertain: !!c.u, dataset_label: ST[i].ds.l};
  }
  NOTES.forEach((note, n) => {
    const r = rating(n), st = noteStats(n);
    notes[note.id] = {realism: r.r || null, comment: r.c || '', clinical_error: r.ce === 'yes' ? true : r.ce === 'no' ? false : null,
      contradiction: r.ic === 'yes' ? true : r.ic === 'no' ? false : null, n_verified: st.v, n_statements: st.k, share: note.share, core: !!note.core};
  });
  return {annotator: S.annotator, mode: 'synthetic_read', share: Number(S.share), exported_at: new Date().toISOString(),
    tool: {version: META.tool_version, built_at: META.built_at, data_version: META.data_version, notes_file: META.notes_file, sample_file: META.sample_file},
    n_notes: NOTES.length, n_statements: ST.length, n_verified: nv, labels, notes};
}
function exportText(exp) {
  const head = Object.assign({}, exp);
  delete head.labels;
  delete head.notes;
  const top = JSON.stringify(head, null, 1);
  const block = obj => Object.keys(obj).map(k => '  ' + JSON.stringify(k) + ': ' + JSON.stringify(obj[k])).join(',\n');
  return top.slice(0, top.lastIndexOf('}')).replace(/\s*$/, '') + ',\n "notes": {\n' + block(exp.notes) + '\n },\n "labels": {\n' + block(exp.labels) + '\n }\n}\n';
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
  const exp = buildExport(), d = new Date(), p2 = x => String(x).padStart(2, '0');
  const name = `consulttrace_synthread_${slug(S.annotator)}_${d.getFullYear()}${p2(d.getMonth() + 1)}${p2(d.getDate())}-${p2(d.getHours())}${p2(d.getMinutes())}.json`;
  download(name, exportText(exp));
  S.exported_at = exp.exported_at;
  saveNow();
  renderTop();
  if (tab === 'summary') renderSummary();
  const rated = Object.values(exp.notes).filter(x => x.realism).length;
  toast(`Exported ${fmt(exp.n_verified)} checked statements and ${plural(rated, 'realism rating')} → ${name}`, 4200);
}
async function doImport(file) {
  let o;
  try { o = JSON.parse(await file.text()); } catch (e) { toast(`“${file.name}” is not valid JSON — choose a file made with Export.`, 5000); return; }
  if (!o || typeof o.labels !== 'object' || Array.isArray(o.labels) || (o.mode && o.mode !== 'synthetic_read')) { toast(`“${file.name}” is not an export of this tool.`, 5000); return; }
  const name = String(o.annotator || '').trim() || S.annotator, entries = {}, ratings = {};
  let unknown = 0;
  for (const [sid, x] of Object.entries(o.labels)) {
    const i = ID.get(sid);
    if (i === undefined) { unknown++; continue; }
    if (!x || !x.verified || !LABELS.includes(x.label)) continue;
    entries[sid] = {l: x.label, u: !!x.uncertain, v: true, t: Date.now(), pre: LABELS.includes(x.dataset_label) ? x.dataset_label : ST[i].ds.l};
  }
  const yn = v => v === true ? 'yes' : v === false ? 'no' : null;
  for (const [nid, x] of Object.entries(o.notes || {})) if (NID.has(nid) && x) ratings[nid] = {r: x.realism || null, c: x.comment || '', ce: yn(x.clinical_error), ic: yn(x.contradiction)};
  const n = Object.keys(entries).length, share = String(o.share) === '2' ? '2' : '1';
  const msg = `Load ${fmt(n)} checked statements and ${plural(Object.values(ratings).filter(x => x.r).length, 'realism rating')} from “${file.name}”?\n\nReader: ${name} · share ${share}`
    + (unknown ? `\n${unknown} unknown statement ids will be skipped (export of another sample?).` : '')
    + `\n\nThis replaces the progress saved in this browser for ${name}.`;
  if (!window.confirm(msg)) return;
  saveNow();
  const old = parseJSON(lsGet(stateKey(name)));
  S = Object.assign(newState(name, share), old && old.entries ? old : {}, {annotator: name, share, entries, ratings, exported_at: o.exported_at || null});
  undoStack = [];
  applySession();
  saveNow();
  toast(`Loaded ${fmt(n)} checked statements from ${file.name}`, 4500);
}

/* ================= session & start screen ================= */
function defaultShare(name) {
  const names = META.names || [], k = names.findIndex(x => slug(x) === slug(name));
  return k === 1 ? '2' : '1';
}
function startShare() { const r = document.querySelector('input[name="share"]:checked'); return r ? r.value : '1'; }
function updateResume() {
  const name = $('nameIn').value.trim(), btn = $('startBtn');
  btn.disabled = !name;
  const st = name ? parseJSON(lsGet(stateKey(name))) : null;
  let msg;
  if (!name) msg = 'Type your name to begin — it is written into your export file.';
  else if (st) msg = `Saved progress in this browser: ${plural(Object.keys(st.entries || {}).length, 'statement')} checked, ${plural(Object.values(st.ratings || {}).filter(x => x && x.r).length, 'note')} rated${st.saved_at ? ', last saved ' + when(st.saved_at) : ''}.`;
  else msg = 'No saved progress for this name in this browser — you start fresh from the dataset labels.';
  $('resumeInfo').textContent = msg;
  btn.textContent = st ? 'Continue reading' : 'Start reading';
}
function onNameInput() {
  const name = $('nameIn').value.trim(), st = name ? parseJSON(lsGet(stateKey(name))) : null;
  const share = st && (st.share === '1' || st.share === '2') ? st.share : defaultShare(name);
  $$('input[name="share"]').forEach(r => { r.checked = r.value === share; });
  updateResume();
}
function showStart() {
  if (S) saveNow();
  const last = parseJSON(lsGet(LS + '.last'));
  $('nameIn').value = S ? S.annotator : (last && last.annotator) || '';
  const share = S ? S.share : (last && last.share) || defaultShare($('nameIn').value);
  $$('input[name="share"]').forEach(r => { r.checked = r.value === share; });
  $('startCancel').hidden = !S;
  updateResume();
  $('start').hidden = false;
  setTimeout(() => $('nameIn').focus(), 30);
}
function begin(ev) {
  ev.preventDefault();
  const name = $('nameIn').value.trim().replace(/\s+/g, ' '), share = startShare();
  if (!name) return;
  if (S) saveNow();
  const st = parseJSON(lsGet(stateKey(name)));
  S = Object.assign(newState(name, share), st && st.entries ? st : {}, {annotator: name, share});
  undoStack = [];
  $('start').hidden = true;
  if (document.activeElement) document.activeElement.blur();
  applySession();
  saveNow();
}
function applySession() {
  sanitize();
  $('whoBtn').textContent = `${S.annotator} · share ${S.share}`;
  $('filterChk').checked = !!S.filter;
  $('listFilter').value = S.listFilter || 'mycore';
  if (!$('listFilter').value) $('listFilter').value = 'mycore';
  $('searchIn').value = '';
  setBanner('tabs', null);
  renderNoteList();
  const n = S.pos.note ? NOTES.findIndex(x => x.id === S.pos.note) : -1;
  openNote(n >= 0 ? n : (LIST.length ? LIST[0] : 0));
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
function openHelp() { $('help').hidden = false; $('helpClose').focus(); }
function closeHelp() { $('help').hidden = true; if (document.activeElement) document.activeElement.blur(); }

/* ================= keyboard & mouse ================= */
function keyName(e) {
  if (e.key === '?' || (e.code === 'Slash' && e.shiftKey)) return '?';
  if (/^Digit[1-6]$/.test(e.code)) return (e.shiftKey ? 'S' : '') + e.code.slice(-1);
  if (/^Numpad[1-6]$/.test(e.code)) return e.code.slice(-1);
  if (/^[1-6]$/.test(e.key)) return e.key;
  if (e.key && e.key.length === 1 && /[a-z]/i.test(e.key)) return e.key.toLowerCase();
  if (/^Key[A-Z]$/.test(e.code)) return e.code.slice(3).toLowerCase();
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
  if (/^S[1-5]$/.test(k)) { e.preventDefault(); setRealism(curNote, +k[1]); return; }
  switch (k) {
    case 'u': e.preventDefault(); if (sel != null) toggleUnc(sel); return;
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
  // keep keyboard focus on the page (not on the clicked button) so Enter keeps meaning "agree & next"
  const b = e.target.closest && e.target.closest('button');
  if (!b || b.closest('.overlay')) return;
  e.preventDefault();
  const a = document.activeElement;
  if (a && a !== document.body && a.matches('input,select,textarea,button')) a.blur();
}

/* ================= wiring ================= */
function wire() {
  $('startForm').addEventListener('submit', begin);
  $('nameIn').addEventListener('input', onNameInput);
  $$('input[name="share"]').forEach(r => r.addEventListener('change', updateResume));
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
  $('rows').addEventListener('click', e => { const row = e.target.closest('.row'); if (row && +row.dataset.i !== sel) selectRow(+row.dataset.i, false); });
  $('filterChk').addEventListener('change', e => { setFilter(e.target.checked); e.target.blur(); });
  $('bulkBtn').addEventListener('click', bulkApply);
  $('prevNote').addEventListener('click', () => stepNote(-1));
  $('nextNote').addEventListener('click', () => stepNote(1));
  $('dkLabels').addEventListener('click', e => { const b = e.target.closest('[data-label]'); if (b && sel != null) applyLabel(sel, b.dataset.label); });
  $('dkUnc').addEventListener('click', () => { if (sel != null) toggleUnc(sel); });
  $('dkReset').addEventListener('click', () => { if (sel != null) resetStmt(sel); });
  $('dkVerify').addEventListener('click', verifyAndNext);
  $('rateBtns').addEventListener('click', e => { const b = e.target.closest('[data-r]'); if (b) setRealism(curNote, +b.dataset.r); });
  $('cmtIn').addEventListener('input', e => setComment(curNote, e.target.value));
  $('ceBtns').addEventListener('click', e => { const b = e.target.closest('[data-ce]'); if (b) setFlag(curNote, 'ce', b.dataset.ce); });
  $('icBtns').addEventListener('click', e => { const b = e.target.closest('[data-ic]'); if (b) setFlag(curNote, 'ic', b.dataset.ic); });
  $('sumPaper').addEventListener('click', e => {
    const b = e.target.closest('[data-i]');
    if (b) { jumpTo(+b.dataset.i); return; }
    const nb = e.target.closest('[data-n]');
    if (nb) { setTab('notes'); openNote(+nb.dataset.n); }
  });
  document.addEventListener('keydown', onKey);
  document.addEventListener('mousedown', onMouseDown);
  window.addEventListener('beforeunload', () => { if (saveTimer) saveNow(); });
  document.addEventListener('visibilitychange', () => { if (document.visibilityState === 'hidden' && saveTimer) saveNow(); });
  window.addEventListener('storage', e => {
    if (S && e.key === stateKey(S.annotator)) setBanner('tabs', '<b>This session is also open in another tab or window.</b> Both autosave to the same place, so keep only one open.', 'warn');
  });
}
function init() {
  $('teamNames').innerHTML = (META.names || []).map(n => `<option value="${esc(n)}"></option>`).join('');
  const sh = s => NOTES.filter(n => n.share === s), coreN = s => sh(s).filter(n => n.core).length;
  $('startLede').textContent = `${NOTES.length} synthetic consultation notes (the QA sample), ${fmt(ST.length)} statements. Each statement shows the label the dataset gives it: press Enter if you agree, or 1–6 to correct it. Then rate how realistic the note is (1–5) and leave a comment.`;
  $('share1Txt').textContent = `Notes #1, #3, #5, … (${sh(1).length} notes). Read the ${coreN(1)} core notes first.` + (META.names && META.names[0] ? ` Suggested: ${META.names[0]}.` : '');
  $('share2Txt').textContent = `Notes #2, #4, #6, … (${sh(2).length} notes). Read the ${coreN(2)} core notes first.` + (META.names && META.names[1] ? ` Suggested: ${META.names[1]}.` : '');
  $('startFine').textContent = `Dataset labels from ${META.notes_file}; sample ${META.sample_file}. Built ${when(META.built_at)} (data ${META.data_version}). Works offline. Progress autosaves in this browser; Export saves the file to compare.`;
  if (!lsSet(LS + '.probe', '1')) setSaveState('error');
  if (window.ResizeObserver) new ResizeObserver(() => { $('scroller').style.paddingBottom = ($('dock').offsetHeight + 56) + 'px'; }).observe($('dock'));
  wire();
  showStart();
}
init();
})();
"""

if __name__ == "__main__":
    sys.exit(main())
