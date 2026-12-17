"""Readable deliberation transcripts of the AI judge panel, and a ranked list of showcase candidates.

For every statement the judges did not label unanimously in round 0: the statement in its note context (section,
previous and next statement), the votes of every round with each judge's reason (round 0) or argument (rounds 1..3),
attributed by role, and the outcome (final label and source, round-0 majority label, reference label).

Outputs (<phase dir>/transcripts/). They quote the notes, so for the real phases they are not published:
  index.md                 one row per disputed statement: round-0 votes, rounds, outcome, showcase score, link
  <note_id>.md             the transcripts of the note's disputed statements
  showcase_candidates.md   the --top N (default 10) disputed statements best suited to illustrate the panel, ranked by a
                           fixed score: binary dispute in round 0 (+3), the round-0 minority view convinced the majority
                           (+3), two or more rounds (+2), resolved by consensus rather than the fallback (+1), most
                           deliberation arguments cite a guideline rule (+1), every argument within 50 words (+1);
                           ties: more rounds, then packet order

Usage:
  PYTHONPATH=src .venv/bin/python -m consulttrace.panel.transcripts --phase syn|dev|test [--top 10]
"""
from __future__ import annotations

import argparse
import collections
import re
import sys

from consulttrace.panel.aggregate import load_state
from consulttrace.panel.common import (ARGUMENT_MAX_WORDS, JUDGES, ROLE_TITLES, ROOT, Phase, PanelError, decide,
                                       load_notes_checked, read_json, read_jsonl, show)
from consulttrace.panel.stats import load_reference

CITE = re.compile(r"§|\brule\b|\bA(?:10|[1-9])\b|\bsection\b|guideline", re.I)


def _cell(text: str) -> str:
    return str(text).replace("|", "\\|")


def anchor(sid: str) -> str:
    return "s-" + re.sub(r"[^A-Za-z0-9]+", "-", sid).strip("-").lower()


def note_file(nid: str) -> str:
    return re.sub(r"[^A-Za-z0-9_.-]+", "_", nid) + ".md"


def _tally(by_judge: dict[str, dict]) -> str:
    c = collections.Counter(v["label"] for v in by_judge.values())
    return " · ".join(f"{lab} {n}" for lab, n in c.most_common())


def showcase_score(row: dict, votes: dict[int, dict[str, dict[str, dict]]]) -> tuple[int, list[str]]:
    sid = row["statement_id"]
    r0 = votes[0][sid]
    c0 = collections.Counter(v["label"] for v in r0.values())
    r0maj = decide([(r0[j]["label"], r0[j]["subtype"]) for j in JUDGES]).label
    score, why = 0, []
    if 0 < c0["CRITICAL"] < len(JUDGES):
        score += 3
        why.append("binary dispute in round 0 (+3)")
    if row["label"] != r0maj and c0[row["label"]] > 0:
        score += 3
        why.append(f"round-0 minority view ({row['label']}, {c0[row['label']]} of {len(JUDGES)}) convinced the majority (+3)")
    if row["rounds"] >= 2:
        score += 2
        why.append(f"{row['rounds']} rounds (+2)")
    if row["source"].startswith("panel:consensus"):
        score += 1
        why.append("consensus reached (+1)")
    args = [votes[r][sid][j]["argument"] for r in range(1, row["rounds"] + 1) for j in JUDGES if sid in votes.get(r, {})]
    if args and sum(bool(CITE.search(a)) for a in args) >= 0.6 * len(args):
        score += 1
        why.append("most arguments cite a guideline rule (+1)")
    if args and all(len(a.split()) <= ARGUMENT_MAX_WORDS for a in args):
        score += 1
        why.append("every argument within the word limit (+1)")
    return score, why


def render_transcript(row: dict, stmts: list[dict], votes, ref_name: str, ref: tuple, r0maj: tuple,
                      level: str = "##") -> list[str]:
    sid = row["statement_id"]
    pos = next(k for k, s in enumerate(stmts) if s["statement_id"] == sid)
    s = stmts[pos]
    nid = sid.rpartition("#")[0]
    out = [f'<a id="{anchor(sid)}"></a>', "", f"{level} [{sid}] → {show(row['label'], row['subtype'])}", "",
           f"Note `{nid}` · section: {s['section'] or '(no section heading)'} · outcome **{show(row['label'], row['subtype'])}** "
           f"(`{row['source']}`, {row['rounds']} deliberation round{'s' if row['rounds'] != 1 else ''}) · round-0 majority: "
           f"{show(*r0maj)} · {ref_name}: {show(*ref)}", "", "Context:", ""]
    for k in (pos - 1, pos, pos + 1):
        if 0 <= k < len(stmts):
            t = stmts[k]
            txt = ("• " if t["is_list_item"] else "") + t["text"]
            out.append(f"> {'**' + txt + '**' if k == pos else txt} `[{t['statement_id']}]`")
            out.append(">")
    out = out[:-1] + [""]
    for r in range(row["rounds"] + 1):
        by_j = votes[r][sid]
        out += [f"**Round {r}** — {_tally(by_j)}", ""]
        if r == 0:
            out += ["| judge | label | confidence | reason |", "|---|---|---|---|"]
            out += [f"| {ROLE_TITLES[j]} | {show(by_j[j]['label'], by_j[j]['subtype'])} | {by_j[j]['confidence']} | "
                    f"{_cell(by_j[j]['reason'])} |" for j in JUDGES]
        else:
            out += ["| judge | label | changed | argument |", "|---|---|---|---|"]
            out += [f"| {ROLE_TITLES[j]} | {show(by_j[j]['label'], by_j[j]['subtype'])} | "
                    f"{'yes' if by_j[j]['changed'] else 'no'} | {_cell(by_j[j]['argument'])} |" for j in JUDGES]
        out.append("")
    how = {"panel:majority": "majority of the round-3 votes (>= 3 of 5)",
           "panel:majority_tiebreak": "fallback: binary majority, then the most frequent label of that side "
                                      "(tie-break precedence where needed)"}.get(row["source"], "all five judges agree")
    out += [f"**Outcome:** {show(row['label'], row['subtype'])} — {how}"
            + ("; differs from the round-0 majority label." if row["changed_by_deliberation"] else "."), ""]
    return out


def build(phase: Phase, top: int = 10) -> dict:
    man_path = phase.final_dir / "manifest.json"
    if not man_path.exists():
        raise PanelError(f"{phase.rel(man_path)}: finalize the phase first (python -m consulttrace.panel.aggregate)")
    rounds_run = read_json(man_path)["counts"]["rounds_run"]
    st = load_state(phase, rounds_run)
    rows = [r for r in read_jsonl(phase.final_dir / "labels.jsonl") if not r["unanimous_r0"]]
    r0maj = {r["statement_id"]: (r["label"], r["subtype"]) for r in read_jsonl(phase.final_dir / "labels_r0maj.jsonl")}
    by_note = collections.defaultdict(list)
    for r in rows:
        by_note[r["statement_id"].rpartition("#")[0]].append(r)
    notes = load_notes_checked(phase, st.key, list(by_note)) if by_note else {}
    ref_name, ref = load_reference(phase, {r["statement_id"] for r in rows}) if rows else ("reference", {})
    out_dir = phase.transcripts_dir
    out_dir.mkdir(parents=True, exist_ok=True)
    for old in out_dir.glob("*.md"):
        old.unlink()
    scored = []
    for nid, nrows in by_note.items():
        lines = [f"# Deliberation transcripts — note `{nid}`", "",
                 f"{len(nrows)} statements disputed in round 0. Answers are attributed by role. "
                 "[Index](index.md)", ""]
        for r in nrows:
            lines += render_transcript(r, notes[nid], st.votes, ref_name, ref[r["statement_id"]], r0maj[r["statement_id"]])
            sc, why = showcase_score(r, st.votes)
            scored.append((sc, why, r))
        (out_dir / note_file(nid)).write_text("\n".join(lines), encoding="utf-8")
    order = {sid: k for k, sid in enumerate(st.order)}
    ranked = sorted(scored, key=lambda x: (-x[0], -x[2]["rounds"], order[x[2]["statement_id"]]))
    rank_of = {x[2]["statement_id"]: k for k, x in enumerate(ranked, 1)}
    idx = [f"# Deliberation transcripts — phase `{phase.name}`", "",
           f"{len(rows)} of {len(st.order):,} statements were disputed in round 0 (the five judges did not all give the "
           f"same label). One file per note; [showcase candidates](showcase_candidates.md). These files quote the "
           "notes" + (": MTSamples text, not for publication." if phase.is_real else "."), "",
           "| statement | section | round-0 votes | binary dispute | rounds | final | source | changed by deliberation | "
           "showcase rank |", "|---|---|---|---|---|---|---|---|---|"]
    for r in sorted(rows, key=lambda x: order[x["statement_id"]]):
        sid = r["statement_id"]
        nid = sid.rpartition("#")[0]
        sec = next(s["section"] for s in notes[nid] if s["statement_id"] == sid)
        c0 = collections.Counter(v["label"] for v in st.votes[0][sid].values())
        idx.append(f"| [{sid}]({note_file(nid)}#{anchor(sid)}) | {_cell(sec) or '–'} | {_tally(st.votes[0][sid])} | "
                   f"{'yes' if 0 < c0['CRITICAL'] < len(JUDGES) else 'no'} | {r['rounds']} | {show(r['label'], r['subtype'])} | "
                   f"{r['source']} | {'yes' if r['changed_by_deliberation'] else 'no'} | {rank_of[sid]} |")
    (out_dir / "index.md").write_text("\n".join(idx) + "\n", encoding="utf-8")
    show_lines = [f"# Showcase candidates — phase `{phase.name}`", "",
                  f"The {min(top, len(ranked))} highest-scoring of {len(ranked)} disputed statements. Score: binary dispute "
                  "in round 0 +3; the round-0 minority view convinced the majority +3; two or more rounds +2; consensus "
                  "rather than the fallback +1; most arguments cite a guideline rule +1; every argument within 50 words "
                  "+1. Ties: more rounds first, then packet order. [Index](index.md)", ""]
    for k, (sc, why, r) in enumerate(ranked[:top], 1):
        nid = r["statement_id"].rpartition("#")[0]
        show_lines += [f"## {k}. Score {sc}: {'; '.join(why) or 'no criterion met'}", ""]
        show_lines += render_transcript(r, notes[nid], st.votes, ref_name, ref[r["statement_id"]],
                                        r0maj[r["statement_id"]], level="###")
    (out_dir / "showcase_candidates.md").write_text("\n".join(show_lines) + "\n", encoding="utf-8")
    return {"disputed": len(rows), "notes": len(by_note), "top": ranked[:top], "dir": phase.rel(out_dir)}


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--phase", required=True, choices=["syn", "dev", "test"])
    ap.add_argument("--top", type=int, default=10, help="showcase candidates to list (default: %(default)s)")
    ap.add_argument("--root", default=ROOT, help=argparse.SUPPRESS)
    a = ap.parse_args(argv)
    try:
        res = build(Phase(a.phase, a.root), a.top)
    except PanelError as e:
        print(f"ERROR: {e}", file=sys.stderr)
        return 2
    print(f"phase {a.phase}: {res['disputed']} disputed statements in {res['notes']} notes -> {res['dir']}/ "
          f"(index.md, showcase_candidates.md, one file per note)")
    for k, (sc, _, r) in enumerate(res["top"][:5], 1):
        print(f"  {k}. {r['statement_id']} score {sc}: {r['source']}, {r['rounds']} rounds -> {show(r['label'], r['subtype'])}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
