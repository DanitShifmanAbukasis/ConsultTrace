"""Validate a judge's output file of the AI judge panel, and list the statement ids to re-run.

Checks (an error makes the file unusable; the orchestrator re-runs only the listed ids):
  * every line is a JSON object; every statement id of the packet appears exactly once; no unknown id;
  * "label" is one of the six labels; "subtype" is one of the six subtypes if the label is CRITICAL, else null;
  * round 0: "confidence" is high | medium | low, and "reason" is a non-empty string;
  * deliberation rounds: "changed" is true | false and agrees with the judge's own previous answer (label or subtype
    differs <=> changed), and "argument" is a non-empty string.
Warnings (reported, not blocking): a reason over 20 words, an argument over 50 words, extra keys.

The expected ids come from the key of the round: packets/key.json (round 0) or deliberation_packets/round{r}/key.json,
found from the file's place in the layout <phase dir>/round{r}/<judge>/batch_NN.jsonl.

Usage:
  PYTHONPATH=src .venv/bin/python -m consulttrace.panel.validate FILE [FILE ...]
  PYTHONPATH=src .venv/bin/python -m consulttrace.panel.validate --phase syn --round 0 [--judge J] [--batch N] [--todo]
      every task of the round, including those whose output does not exist yet; --todo also prints, for every task
      that is not OK, the launch message to (re)start its judge (from the round's key) and the ids to re-run
  PYTHONPATH=src .venv/bin/python -m consulttrace.panel.validate FILE --merge FIX.jsonl
      take from FIX.jsonl the answers to the ids FILE gets wrong (missing, invalid, duplicate) and only those; the
      original is kept as FILE.premergeK and the merge is logged in <judge dir>/merge_log.jsonl
Exit status: 0 all files OK, 1 a file has errors or is missing, 2 usage error.
"""
from __future__ import annotations

import argparse
import json
import re
import sys
from dataclasses import dataclass, field
from pathlib import Path

from consulttrace.panel.common import (ARGUMENT_MAX_WORDS, CONFIDENCE, JUDGES, LABELS, MAX_ROUNDS, REASON_MAX_WORDS,
                                       ROOT, SUBTYPES, Phase, PanelError, jsonl_bytes, now, read_json,
                                       sha256_bytes)

ROUND0_KEYS = ("statement_id", "label", "subtype", "confidence", "reason")
DELIB_KEYS = ("statement_id", "label", "subtype", "changed", "argument")
FILE_RE = re.compile(r"^batch_(\d{2})\.jsonl$")
ROUND_RE = re.compile(r"^round(\d)$")


@dataclass
class Report:
    path: str
    round: int
    expected: list[str]
    valid: dict[str, dict] = field(default_factory=dict)
    missing: list[str] = field(default_factory=list)
    invalid: dict[str, list[str]] = field(default_factory=dict)
    duplicates: list[str] = field(default_factory=list)
    unknown: list[str] = field(default_factory=list)
    parse_errors: list[tuple[int, str]] = field(default_factory=list)
    warnings: list[tuple[str, str]] = field(default_factory=list)
    exists: bool = True

    @property
    def ok(self) -> bool:
        return self.exists and not (self.missing or self.invalid or self.duplicates or self.unknown or self.parse_errors)

    @property
    def rerun(self) -> list[str]:
        """Expected ids without a usable answer, in packet order."""
        bad = set(self.missing) | set(self.invalid) | set(self.duplicates)
        return [sid for sid in self.expected if sid in bad]

    def lines(self, verbose: bool = True) -> list[str]:
        if not self.exists:
            return [f"MISSING FILE {self.path}: {len(self.expected)} statements expected (task not run yet)"]
        head = (f"{'OK' if self.ok else 'ERRORS'} {self.path}: {len(self.expected)} expected, {len(self.valid)} valid, "
                f"{len(self.missing)} missing, {len(self.invalid)} invalid, {len(self.duplicates)} duplicate, "
                f"{len(self.unknown)} unknown, {len(self.parse_errors)} unreadable lines, {len(self.warnings)} warnings")
        out = [head]
        if verbose:
            out += [f"  LINE {n}: {msg}" for n, msg in self.parse_errors]
            out += [f"  MISSING {sid}" for sid in self.missing]
            out += [f"  INVALID {sid}: {'; '.join(msgs)}" for sid, msgs in self.invalid.items()]
            out += [f"  DUPLICATE {sid}" for sid in self.duplicates]
            out += [f"  UNKNOWN {sid} (not in this packet: remove the line)" for sid in self.unknown]
            out += [f"  WARNING {sid}: {msg}" for sid, msg in self.warnings]
        if self.rerun:
            out.append(f"  RERUN {len(self.rerun)} ids: {' '.join(self.rerun)}")
        return out


def words(text: str) -> int:
    return len(str(text).split())


def check_record(rec: dict, r: int, prev: tuple[str, str | None] | None) -> tuple[list[str], list[str]]:
    """(errors, warnings) of one answer of round r; prev = the judge's own (label, subtype) of round r-1."""
    errors, warns = [], []
    keys = ROUND0_KEYS if r == 0 else DELIB_KEYS
    missing_keys = [k for k in keys if k not in rec]
    if missing_keys:
        errors.append(f"missing keys {missing_keys}")
    extra = sorted(set(rec) - set(keys))
    if extra:
        warns.append(f"extra keys {extra} (ignored)")
    label, sub = rec.get("label"), rec.get("subtype")
    if label not in LABELS:
        errors.append(f"label {label!r} is not one of {', '.join(LABELS)}")
    elif label == "CRITICAL" and sub not in SUBTYPES:
        errors.append(f"subtype {sub!r}: a CRITICAL label needs one of {', '.join(SUBTYPES)}")
    elif label != "CRITICAL" and "subtype" in rec and sub is not None:
        errors.append(f"subtype must be null for {label} (got {sub!r})")
    if r == 0:
        if "confidence" in rec and rec["confidence"] not in CONFIDENCE:
            errors.append(f"confidence {rec['confidence']!r} is not one of {', '.join(CONFIDENCE)}")
        text, limit, name = rec.get("reason"), REASON_MAX_WORDS, "reason"
    else:
        ch = rec.get("changed")
        if "changed" in rec and not isinstance(ch, bool):
            errors.append(f"changed must be true or false (got {ch!r})")
        elif isinstance(ch, bool) and prev is not None and label in LABELS:
            differs = (label, sub if label == "CRITICAL" else None) != prev
            if ch != differs:
                was = prev[0] + (f"/{prev[1]}" if prev[1] else "")
                errors.append(f"changed={str(ch).lower()} but your previous answer was {was} and this answer "
                              f"{'differs' if differs else 'is the same'}")
        text, limit, name = rec.get("argument"), ARGUMENT_MAX_WORDS, "argument"
    if name in rec:
        if not isinstance(text, str) or not text.strip():
            errors.append(f"{name} must be a non-empty string")
        elif words(text) > limit:
            warns.append(f"{name} has {words(text)} words (limit {limit})")
    return errors, warns


def validate_lines(lines: list[str], expected: list[str], r: int, prev: dict[str, tuple] | None = None,
                   path: str = "<lines>") -> Report:
    rep = Report(path=path, round=r, expected=list(expected))
    want = set(expected)
    seen: dict[str, int] = {}
    good: dict[str, dict] = {}
    for n, line in enumerate(lines, 1):
        if not line.strip():
            continue
        try:
            rec = json.loads(line)
        except ValueError as e:
            rep.parse_errors.append((n, f"not valid JSON ({e.msg})"))
            continue
        if not isinstance(rec, dict) or not isinstance(rec.get("statement_id"), str):
            rep.parse_errors.append((n, "not a JSON object with a string statement_id"))
            continue
        sid = rec["statement_id"]
        if sid not in want:
            rep.unknown.append(sid)
            continue
        seen[sid] = seen.get(sid, 0) + 1
        errors, warns = check_record(rec, r, (prev or {}).get(sid))
        rep.warnings += [(sid, w) for w in warns]
        if errors:
            rep.invalid.setdefault(sid, []).extend(errors)
        else:
            good[sid] = rec
    rep.duplicates = [sid for sid in expected if seen.get(sid, 0) > 1]
    for sid in rep.duplicates:
        rep.invalid.pop(sid, None)
    rep.missing = [sid for sid in expected if sid not in seen]
    rep.valid = {sid: good[sid] for sid in expected if sid in good and sid not in rep.duplicates and sid not in rep.invalid}
    return rep


def validate_file(path: Path, expected: list[str], r: int, prev: dict[str, tuple] | None = None,
                  shown: str | None = None) -> Report:
    path = Path(path)
    if not path.exists():
        rep = Report(path=shown or str(path), round=r, expected=list(expected), exists=False)
        rep.missing = list(expected)
        return rep
    return validate_lines(path.read_text(encoding="utf-8").splitlines(), expected, r, prev, shown or str(path))


# ----------------------------------------------------------------------------------------------------------------
# expected ids from the layout
# ----------------------------------------------------------------------------------------------------------------
def round_key(base: Path, r: int) -> dict:
    p = base / "packets" / "key.json" if r == 0 else base / "deliberation_packets" / f"round{r}" / "key.json"
    if not p.exists():
        raise PanelError(f"{p}: no key for round {r} (round 0: panel.packets; round r: panel.aggregate --round r-1)")
    return read_json(p)


def expected_for(key: dict, r: int, judge: str, b: int) -> tuple[list[str], dict[str, tuple] | None]:
    """(statement ids of batch b, the judge's previous (label, subtype) per id or None for round 0)."""
    batch = next((x for x in key["batches"] if x["batch"] == b), None)
    if batch is None:
        raise PanelError(f"round {r} has no batch {b} (batches 1..{len(key['batches'])})")
    if r == 0:
        return list(batch["statement_ids"]), None
    pv = key["previous_votes"]
    return list(batch["statement_ids"]), {sid: (pv[sid][judge]["label"], pv[sid][judge]["subtype"])
                                          for sid in batch["statement_ids"]}


def locate(path: Path) -> tuple[Path, int, str, int]:
    """(phase dir, round, judge, batch) of <phase dir>/round{r}/<judge>/batch_NN.jsonl."""
    path = Path(path).resolve()
    m_file, m_round = FILE_RE.match(path.name), ROUND_RE.match(path.parent.parent.name)
    judge = path.parent.name
    if not (m_file and m_round and judge in JUDGES):
        raise PanelError(f"{path}: not a judge output path <phase dir>/round<r>/<judge>/batch_NN.jsonl "
                         f"(judges: {', '.join(JUDGES)})")
    return path.parents[2], int(m_round.group(1)), judge, int(m_file.group(1))


def validate_path(path: Path, root: Path = ROOT) -> Report:
    base, r, judge, b = locate(path)
    ids, prev = expected_for(round_key(base, r), r, judge, b)
    p = Path(path).resolve()
    shown = p.relative_to(Path(root).resolve()).as_posix() if p.is_relative_to(Path(root).resolve()) else str(p)
    return validate_file(p, ids, r, prev, shown)


def validate_round(phase: Phase, r: int, judges=JUDGES, batches=None) -> list[Report]:
    """Reports for every task of round r (a missing output file is a report with exists=False)."""
    if not 0 <= r <= MAX_ROUNDS:
        raise PanelError(f"round must be 0..{MAX_ROUNDS}")
    key = round_key(phase.base, r)
    out = []
    for b in [x["batch"] for x in key["batches"]] if batches is None else batches:
        for judge in judges:
            ids, prev = expected_for(key, r, judge, b)
            path = phase.judge_file(r, judge, b)
            out.append(validate_file(path, ids, r, prev, phase.rel(path)))
    return out


# ----------------------------------------------------------------------------------------------------------------
# merge of a fix file
# ----------------------------------------------------------------------------------------------------------------
def merge(path: Path, fix: Path, root: Path = ROOT) -> tuple[Report, list[str], list[str]]:
    """Replace the unusable answers of `path` by the valid answers of `fix` to exactly those ids.
    Returns (report of the merged file, ids taken from the fix, fix lines rejected)."""
    path, fix = Path(path).resolve(), Path(fix).resolve()
    base, r, judge, b = locate(path)
    ids, prev = expected_for(round_key(base, r), r, judge, b)
    main_rep = validate_file(path, ids, r, prev)
    todo = main_rep.rerun
    if not todo:
        raise PanelError(f"{path.name} has no missing or invalid answers: nothing to merge")
    fix_rep = validate_lines(fix.read_text(encoding="utf-8").splitlines(), todo, r, prev, str(fix))
    taken = [sid for sid in todo if sid in fix_rep.valid]
    rejected = ([f"{sid}: not among the ids to re-run" for sid in fix_rep.unknown]
                + [f"{sid}: {'; '.join(m)}" for sid, m in fix_rep.invalid.items()]
                + [f"{sid}: duplicate in the fix file" for sid in fix_rep.duplicates]
                + [f"line {n}: {m}" for n, m in fix_rep.parse_errors])
    if not taken:
        raise PanelError(f"the fix file has no valid answer to the ids to re-run ({len(todo)}); rejected: {rejected[:5]}")
    merged = {**main_rep.valid, **{sid: fix_rep.valid[sid] for sid in taken}}
    k = 1
    while (path.parent / f"{path.name}.premerge{k}").exists():
        k += 1
    backup = path.parent / f"{path.name}.premerge{k}"
    original = path.read_bytes()
    backup.write_bytes(original)
    path.write_bytes(jsonl_bytes(merged[sid] for sid in ids if sid in merged))
    log = {"time": now(), "file": path.name, "backup": backup.name, "sha256_before": sha256_bytes(original),
           "sha256_after": sha256_bytes(path.read_bytes()), "fix_file": str(fix), "fix_sha256": sha256_bytes(fix.read_bytes()),
           "replaced_ids": taken, "rejected": rejected}
    with open(path.parent / "merge_log.jsonl", "a", encoding="utf-8") as fh:
        fh.write(json.dumps(log, ensure_ascii=False) + "\n")
    return validate_path(path, root), taken, rejected


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("files", nargs="*", type=Path, help="judge output files (<phase dir>/round<r>/<judge>/batch_NN.jsonl)")
    ap.add_argument("--phase", choices=["syn", "dev", "test"], help="validate every task of a round instead")
    ap.add_argument("--round", type=int, help="with --phase: the round (0..3)")
    ap.add_argument("--judge", choices=JUDGES, help="with --phase: only this judge")
    ap.add_argument("--batch", type=int, help="with --phase: only this batch")
    ap.add_argument("--merge", type=Path, metavar="FIX", help="merge the answers of FIX into the single FILE")
    ap.add_argument("--quiet", action="store_true", help="one line per file")
    ap.add_argument("--todo", action="store_true", help="with --phase: launch messages of the tasks that are not OK")
    ap.add_argument("--root", type=Path, default=ROOT, help=argparse.SUPPRESS)
    a = ap.parse_args(argv)
    try:
        if a.merge:
            if len(a.files) != 1:
                raise PanelError("--merge needs exactly one FILE")
            rep, taken, rejected = merge(a.files[0], a.merge, a.root)
            print(f"merged {len(taken)} answers from {a.merge} into {a.files[0]}" +
                  (f"; rejected {len(rejected)}: " + "; ".join(rejected[:10]) if rejected else ""))
            reports = [rep]
        elif a.phase is not None:
            if a.round is None or a.files:
                raise PanelError("--phase needs --round and no FILE arguments")
            phase = Phase(a.phase, a.root)
            reports = validate_round(phase, a.round, [a.judge] if a.judge else JUDGES, [a.batch] if a.batch else None)
            launch = {t["output"]: t["launch"] for t in round_key(phase.base, a.round).get("tasks", [])}
        elif a.files:
            reports = [validate_path(f, a.root) for f in a.files]
        else:
            raise PanelError("give FILE arguments or --phase and --round")
    except PanelError as e:
        print(f"ERROR: {e}", file=sys.stderr)
        return 2
    for rep in reports:
        print("\n".join(rep.lines(verbose=not a.quiet)))
    if a.todo and a.phase is not None:
        todo = [rep for rep in reports if not rep.ok]
        print(f"\nTODO: {len(todo)} tasks to (re)run")
        for rep in todo:
            fix = ""
            if rep.exists:
                ids = " ".join(rep.rerun) or "(none: remove the unknown or unreadable lines)"
                fix = (f" The file exists: correct or add the answers to only these statement ids and keep every other "
                       f"line unchanged: {ids}.")
            print(f"- {rep.path}: {launch.get(rep.path, '(no task in the key)')}{fix}")
    n_ok = sum(rep.ok for rep in reports)
    not_run = sum(not rep.exists for rep in reports)
    bad = [rep for rep in reports if rep.exists and not rep.ok]
    print(f"{n_ok} of {len(reports)} files OK" + (f"; {not_run} not written yet" if not_run else "")
          + (f"; {len(bad)} with errors: {sum(len(rep.rerun) for rep in bad)} statement ids to re-run" if bad else ""))
    return 0 if n_ok == len(reports) else 1


if __name__ == "__main__":
    sys.exit(main())
