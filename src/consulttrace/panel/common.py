"""Shared definitions of the AI judge panel (docs/panel_protocol.md).

* the label set, the five judges (roles) and the fixed orders used by the decision rule;
* the three phases and their file layout;
* label-free loading of the notes of a phase: the only path from the statement files to a judge packet;
* the decision rule: unanimity, majority (>= 3 of 5 votes), binary-majority fallback with the tie-break precedence;
* rendering of a note as numbered statements, the judges' launch messages, and small I/O helpers (JSON / JSONL,
  SHA-256, all-or-nothing writes that never silently replace different content).

File layout of a phase (data/synthetic/panel_validation/ for syn, data/real/panel/dev/ and data/real/panel/test/):
  packets/batch_NN.md, packets/key.json             round-0 packets (label-free) and their key (statement ids per batch)
  round0/<judge>/batch_NN.jsonl                      one judge's round-0 answers for one packet
  deliberation_packets/round{r}/<judge>/batch_NN.md  round r (1..3): the disputed statements with the previous answers
  deliberation_packets/round{r}/key.json             statement ids per batch and the previous-round votes (text-free)
  round{r}/<judge>/batch_NN.jsonl                    one judge's deliberation answers
  final/                                             labels.jsonl, labels_r0maj.jsonl, votes.jsonl, manifest.json,
                                                     stats.json, stats.md (all text-free)
  transcripts/                                       deliberation transcripts and showcase candidates (quote the notes)
"""
from __future__ import annotations

import collections
import hashlib
import json
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Iterable, Iterator

ROOT = Path(__file__).resolve().parents[3]
PROTOCOL_VERSION = "panel_v1"

LABELS = ("CRITICAL", "HISTORY", "RULED_OUT", "DONE_INPATIENT", "INPATIENT_PLAN", "OTHER")
NONCRITICAL = LABELS[1:]
SUBTYPES = ("MED_START", "MED_CHANGE", "FOLLOW_UP_TEST", "FOLLOW_UP_VISIT", "MONITORING", "RESTRICTION")
CONFIDENCE = ("high", "medium", "low")

# The five judges, in the fixed order used in every packet, file and table. Their role paragraphs are in
# prompts/panel/roles.md (consulttrace.panel.prompts checks that ids and titles match).
JUDGES = ("hospitalist", "pcp", "consultant", "pharmacist", "toc_nurse")
ROLE_TITLES = {"hospitalist": "Hospitalist", "pcp": "Primary-care physician", "consultant": "Consulting specialist",
               "pharmacist": "Clinical pharmacist", "toc_nurse": "Transitions-of-care nurse"}

# Tie-break precedence of the fallback (docs/panel_protocol.md, "Fallback"). The guidelines' edge-case rules (section 4)
# "apply in order": a label assigned by an earlier rule wins over one assigned by a later rule. First rule assigning
# each label: CRITICAL rule 1, INPATIENT_PLAN rule 4, HISTORY rule 7, OTHER rule 8, DONE_INPATIENT rule 10; RULED_OUT is
# assigned by no section-4 rule and comes last.
LABEL_PRECEDENCE = ("CRITICAL", "INPATIENT_PLAN", "HISTORY", "OTHER", "DONE_INPATIENT", "RULED_OUT")
SUBTYPE_ORDER = SUBTYPES  # subtype ties: MED_START, MED_CHANGE, FOLLOW_UP_TEST, FOLLOW_UP_VISIT, MONITORING, RESTRICTION
MAX_ROUNDS = 3
REASON_MAX_WORDS = 20
ARGUMENT_MAX_WORDS = 50
DEFAULT_BATCH_SIZE = 10
ORDER_SALT = "consulttrace-panel-v1"  # note order in the packets: sha1(f"{ORDER_SALT}:{note_id}")

SRC_UNANIMOUS_R0 = "panel:unanimous_r0"
SRC_MAJORITY = "panel:majority"
SRC_TIEBREAK = "panel:majority_tiebreak"
R0MAJ_SOURCES = {"unanimous": "panel_r0maj:unanimous", "majority": "panel_r0maj:majority",
                 "majority_tiebreak": "panel_r0maj:majority_tiebreak"}


def src_consensus(r: int) -> str:
    return f"panel:consensus_r{r}"


PHASES = ("syn", "dev", "test")
PHASE_DIRS = {"syn": "data/synthetic/panel_validation", "dev": "data/real/panel/dev", "test": "data/real/panel/test"}
REAL_SPLITS = {"dev": "real_dev", "test": "real_test"}
FILES = {
    "syn_statements": "data/processed/synthetic_statements.jsonl",  # statements of every final synthetic note
    "syn_sample": "data/synthetic/panel_validation/sample.json",  # the 30 notes of phase syn (sample_syn)
    "real_statements": "data/real/real80_statements.jsonl",  # the 80 real notes' statements: no label field at all
    "silver": "data/real/labels/real80_silver.jsonl",  # reference for the stats of the real phases only
    "freeze": "results/final_freeze_manifest.json",  # systems freeze: unlocks phase test
    "prompts": "prompts/panel",
    "guidelines": "docs/annotation_guidelines.md",
    "labels_dir": "data/real/labels",
}
VALIDATE_CMD = "PYTHONPATH=src .venv/bin/python -m consulttrace.panel.validate {output}"
DELIBERATION_PROMPT = "prompts/panel/deliberation.md"
VOLATILE_KEYS = ("created_at", "created")  # ignored when an existing JSON file is compared with a rebuilt one


class PanelError(Exception):
    """A refused or failed panel step. The command-line tools print it and exit with status 2."""


# ----------------------------------------------------------------------------------------------------------------
# phases and file layout
# ----------------------------------------------------------------------------------------------------------------
@dataclass(frozen=True)
class Phase:
    """One phase of the panel (syn | dev | test) under a project root (the repository, or a test fixture)."""
    name: str
    root: Path = ROOT

    def __post_init__(self) -> None:
        if self.name not in PHASES:
            raise PanelError(f"unknown phase {self.name!r}: choose one of {', '.join(PHASES)}")
        object.__setattr__(self, "root", Path(self.root).resolve())

    def path(self, what: str) -> Path:
        return self.root / FILES[what]

    @property
    def base(self) -> Path:
        return self.root / PHASE_DIRS[self.name]

    @property
    def is_real(self) -> bool:
        return self.name in REAL_SPLITS

    @property
    def packets_dir(self) -> Path:
        return self.base / "packets"

    @property
    def key_file(self) -> Path:
        return self.packets_dir / "key.json"

    def packet_file(self, b: int) -> Path:
        return self.packets_dir / f"batch_{b:02d}.md"

    def round_dir(self, r: int) -> Path:
        return self.base / f"round{r}"

    def judge_file(self, r: int, judge: str, b: int) -> Path:
        return self.round_dir(r) / judge / f"batch_{b:02d}.jsonl"

    def delib_dir(self, r: int) -> Path:
        return self.base / "deliberation_packets" / f"round{r}"

    def delib_key_file(self, r: int) -> Path:
        return self.delib_dir(r) / "key.json"

    def delib_packet_file(self, r: int, judge: str, b: int) -> Path:
        return self.delib_dir(r) / judge / f"batch_{b:02d}.md"

    @property
    def final_dir(self) -> Path:
        return self.base / "final"

    @property
    def transcripts_dir(self) -> Path:
        return self.base / "transcripts"

    def rel(self, p: Path | str) -> str:
        p = Path(p).resolve()
        return p.relative_to(self.root).as_posix() if p.is_relative_to(self.root) else p.as_posix()


def batch_name(b: int) -> str:
    return f"b{b:02d}"


def chunks(items: list, size: int) -> list[list]:
    if size < 1:
        raise PanelError("batch size must be at least 1")
    return [items[i:i + size] for i in range(0, len(items), size)]


# ----------------------------------------------------------------------------------------------------------------
# I/O helpers
# ----------------------------------------------------------------------------------------------------------------
def now() -> str:
    return datetime.now().astimezone().isoformat(timespec="seconds")


def iter_jsonl(path: Path) -> Iterator[dict]:
    with open(path, encoding="utf-8") as fh:
        for line in fh:
            if line.strip():
                yield json.loads(line)


def read_jsonl(path: Path) -> list[dict]:
    return list(iter_jsonl(path))


def read_json(path: Path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def json_bytes(obj) -> bytes:
    return (json.dumps(obj, indent=1, ensure_ascii=False) + "\n").encode("utf-8")


def jsonl_bytes(rows: Iterable[dict]) -> bytes:
    return "".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows).encode("utf-8")


def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


class Writes:
    """All-or-nothing writes that never silently replace different content.

    add() queues files; commit() refuses (PanelError) if any queued file already exists with different content —
    JSON objects are compared without their volatile top-level keys (created_at) — unless force=True. A file whose
    content is unchanged is left untouched, so re-running a step is a no-op that keeps the original timestamps."""

    def __init__(self, force: bool = False):
        self.force = force
        self.queue: dict[Path, bytes] = {}

    def add(self, path: Path, data: bytes | str) -> None:
        self.queue[Path(path)] = data if isinstance(data, bytes) else data.encode("utf-8")

    @staticmethod
    def same(path: Path, data: bytes) -> bool:
        old = path.read_bytes()
        if old == data:
            return True
        if path.suffix == ".json":
            try:
                a, b = json.loads(old), json.loads(data)
            except ValueError:
                return False
            if isinstance(a, dict) and isinstance(b, dict):
                strip = lambda d: {k: v for k, v in d.items() if k not in VOLATILE_KEYS}  # noqa: E731
                return strip(a) == strip(b)
        return False

    def conflicts(self) -> list[Path]:
        return [p for p, d in self.queue.items() if p.exists() and not self.same(p, d)]

    def commit(self, root: Path | None = None) -> tuple[int, int]:
        bad = self.conflicts()
        if bad and not self.force:
            show = [p.relative_to(root).as_posix() if root and p.is_relative_to(root) else str(p) for p in bad]
            raise PanelError(f"{len(bad)} existing files would change ({', '.join(show[:4])}"
                             f"{', ...' if len(show) > 4 else ''}); nothing was written. Re-run with --force only if "
                             "the change is intended (see docs/panel_protocol.md, 'Re-running a step').")
        written = unchanged = 0
        for p, d in self.queue.items():
            if p.exists() and self.same(p, d):
                unchanged += 1
                continue
            p.parent.mkdir(parents=True, exist_ok=True)
            p.write_bytes(d)
            written += 1
        return written, unchanged


# ----------------------------------------------------------------------------------------------------------------
# label-free notes
# ----------------------------------------------------------------------------------------------------------------
def label_free(r: dict) -> dict:
    """The only fields of a statement a packet may show: id, note, position, section, text, list-item flag. No label,
    type, subtype, split, generator, specialty, provenance or any other metadata passes this point."""
    sid = r["statement_id"]
    note_id, _, idx = sid.rpartition("#")
    return {"statement_id": sid, "note_id": note_id, "idx": int(idx), "section": (r.get("section") or "").strip(),
            "text": " ".join(str(r["text"]).split()), "is_list_item": bool(r.get("is_list_item"))}


def note_order(note_ids: Iterable[str]) -> list[str]:
    """Fixed pseudo-random order of the notes in the packets (independent of split, generator or file order)."""
    return sorted(set(note_ids), key=lambda n: hashlib.sha1(f"{ORDER_SALT}:{n}".encode()).hexdigest())


def syn_sample_ids(phase: Phase) -> list[str]:
    p = phase.path("syn_sample")
    if not p.exists():
        raise PanelError(f"{phase.rel(p)} not found: build it first (python -m consulttrace.panel.sample_syn)")
    obj = read_json(p)
    ids = obj.get("note_ids") if isinstance(obj, dict) else obj
    if not isinstance(ids, list) or not ids or len(set(ids)) != len(ids):
        raise PanelError(f"{phase.rel(p)}: expected a non-empty list of unique note ids under 'note_ids'")
    return ids


def require_freeze(phase: Phase) -> dict:
    """Test firewall: the real_test notes are opened only after every final system is frozen (decision D30)."""
    p = phase.path("freeze")
    if not p.exists():
        raise PanelError(f"refused: phase 'test' opens the real_test notes, which requires the systems-freeze manifest "
                         f"{phase.rel(p)} (python -m consulttrace.real.systems_freeze, once every final system is "
                         "frozen). It does not exist.")
    from consulttrace.real import systems_freeze as sfz
    try:
        info = sfz.load(p)
    except SystemExit as e:  # sfz.load refuses a manifest whose prediction files changed after the freeze
        raise PanelError(f"refused: {e}") from None
    return {"path": phase.rel(p), "sha256": info["sha256"], "created_at": info["created_at"]}


def check_freeze_unchanged(phase: Phase, key: dict) -> None:
    """Later steps of phase test: the freeze manifest must still be the one recorded when the packets were built."""
    if phase.name != "test":
        return
    rec = key.get("freeze_manifest") or {}
    p = phase.path("freeze")
    if not p.exists() or sha256_file(p) != rec.get("sha256"):
        raise PanelError(f"refused: {phase.rel(p)} is missing or differs from the systems-freeze manifest recorded in "
                         f"{phase.rel(phase.key_file)} when the test packets were built")


def load_notes(phase: Phase, note_ids: Iterable[str] | None = None) -> dict[str, list[dict]]:
    """note_id -> its statements (label-free fields, sorted by idx), notes in packet order.

    syn: the notes of sample.json, from data/processed/synthetic_statements.jsonl.
    dev / test: the real_dev / real_test notes of data/real/real80_statements.jsonl (a file without any label);
    phase test requires the systems-freeze manifest."""
    if phase.name == "test":
        require_freeze(phase)
    want = set(note_ids) if note_ids is not None else None
    by_note: dict[str, list[dict]] = collections.defaultdict(list)
    if phase.name == "syn":
        want = want if want is not None else set(syn_sample_ids(phase))
        src = phase.path("syn_statements")
        for r in iter_jsonl(src):
            if r["note_id"] in want:
                by_note[r["note_id"]].append(label_free(r))
    else:
        split, src = REAL_SPLITS[phase.name], phase.path("real_statements")
        for r in iter_jsonl(src):
            if r.get("split") == split and (want is None or r["note_id"] in want):
                by_note[r["note_id"]].append(label_free(r))
    if want is not None and set(by_note) != want:
        raise PanelError(f"{phase.rel(src)}: {len(want - set(by_note))} requested notes have no statements, e.g. "
                         f"{sorted(want - set(by_note))[:3]}")
    if not by_note:
        raise PanelError(f"{phase.rel(src)}: no statements found for phase {phase.name}")
    out = {}
    for nid in note_order(by_note):
        stmts = sorted(by_note[nid], key=lambda s: s["idx"])
        if len({s["statement_id"] for s in stmts}) != len(stmts):
            raise PanelError(f"{phase.rel(src)}: duplicate statement ids in note {nid}")
        out[nid] = stmts
    return out


def note_digest(statements: list[dict]) -> str:
    """SHA-256 of a note's label-free statements (recorded in the round-0 key, re-checked whenever a note is rendered)."""
    return sha256_bytes(json.dumps(statements, sort_keys=True, ensure_ascii=False).encode("utf-8"))


def load_notes_checked(phase: Phase, key: dict, note_ids: Iterable[str]) -> dict[str, list[dict]]:
    """load_notes() for notes of the round-0 key, refusing any note whose statements changed since the packets."""
    notes = load_notes(phase, note_ids)
    recorded = key.get("note_sha256", {})
    changed = [nid for nid, st in notes.items() if recorded.get(nid) != note_digest(st)]
    if changed:
        raise PanelError(f"the statements of {len(changed)} notes differ from those in the round-0 packets (e.g. "
                         f"{changed[0]}): the statement file changed after {phase.rel(phase.key_file)} was built")
    return notes


def read_key(phase: Phase) -> dict:
    if not phase.key_file.exists():
        raise PanelError(f"{phase.rel(phase.key_file)}: no packets yet "
                         f"(python -m consulttrace.panel.packets --phase {phase.name})")
    key = read_json(phase.key_file)
    if key.get("phase") != phase.name:
        raise PanelError(f"{phase.rel(phase.key_file)} belongs to phase {key.get('phase')!r}, not {phase.name!r}")
    return key


def key_statement_ids(key: dict) -> list[str]:
    return [sid for b in key["batches"] for sid in b["statement_ids"]]


def prompt_hashes(root: Path) -> dict[str, str]:
    """SHA-256 of every file in prompts/panel/ (recorded in the keys and the final manifest)."""
    d = Path(root) / FILES["prompts"]
    if not d.is_dir():
        return {}
    return {f"{FILES['prompts']}/{f.name}": sha256_file(f) for f in sorted(d.iterdir())
            if f.is_file() and not f.name.startswith(".")}


# ----------------------------------------------------------------------------------------------------------------
# decision rule
# ----------------------------------------------------------------------------------------------------------------
@dataclass(frozen=True)
class Decision:
    label: str
    subtype: str | None
    kind: str  # unanimous | majority | majority_tiebreak
    precedence_used: bool = False  # True when the tie-break precedence had to choose between equally frequent labels


def is_binary_critical(label: str | None) -> bool:
    return label == "CRITICAL"


def show(label: str | None, subtype: str | None = None) -> str:
    """'CRITICAL/MED_START', or the bare label."""
    return f"{label}/{subtype}" if label == "CRITICAL" and subtype else str(label)


def parse_show(s: str) -> tuple[str, str | None]:
    label, _, sub = s.partition("/")
    return label, (sub or None)


def plurality_subtype(subtypes: Iterable[str | None]) -> str | None:
    """Most frequent subtype; ties go to the first in SUBTYPE_ORDER."""
    c = collections.Counter(s for s in subtypes if s)
    if not c:
        return None
    best = max(c.values())
    return next(s for s in SUBTYPE_ORDER if c[s] == best)


def is_unanimous(votes: Iterable[tuple[str, str | None]]) -> bool:
    return len({lab for lab, _ in votes}) == 1


def decide(votes: Iterable[tuple[str, str | None]]) -> Decision:
    """The panel's label from one round of votes [(label, subtype), ...] (one per judge; odd number of judges).

    * all labels equal -> that label ("unanimous");
    * a label with a strict majority (>= 3 of 5) -> that label ("majority");
    * otherwise ("majority_tiebreak"): the binary majority (CRITICAL vs not; never tied with an odd number of votes)
      picks the side, then the most frequent label of that side wins, ties broken by LABEL_PRECEDENCE. With five
      judges the winning side is then always the non-critical one: CRITICAL with >= 3 votes is already a majority.
    Subtype of a CRITICAL decision: plurality among the CRITICAL voters of this round, ties by SUBTYPE_ORDER."""
    votes = list(votes)
    n = len(votes)
    if n == 0 or n % 2 == 0:
        raise ValueError(f"the decision rule needs an odd number of votes, got {n}")
    bad = [lab for lab, _ in votes if lab not in LABELS]
    if bad:
        raise ValueError(f"unknown labels {bad}")
    counts = collections.Counter(lab for lab, _ in votes)
    top = max(counts.values())
    precedence_used = False
    if len(counts) == 1:
        label, kind = votes[0][0], "unanimous"
    elif top > n // 2:
        label, kind = next(lab for lab in LABEL_PRECEDENCE if counts[lab] == top), "majority"
    else:
        side = ("CRITICAL",) if 2 * counts["CRITICAL"] > n else NONCRITICAL
        best = max(counts[lab] for lab in side)
        tied = [lab for lab in LABEL_PRECEDENCE if lab in side and counts[lab] == best]
        label, kind, precedence_used = tied[0], "majority_tiebreak", len(tied) > 1
    subtype = plurality_subtype(s for lab, s in votes if lab == "CRITICAL") if label == "CRITICAL" else None
    return Decision(label, subtype, kind, precedence_used)


# ----------------------------------------------------------------------------------------------------------------
# rendering and launch messages
# ----------------------------------------------------------------------------------------------------------------
def render_note(statements: list[dict], bold: frozenset[str] | set[str] = frozenset()) -> list[str]:
    """A note as numbered statements under their section headings: '- [note#idx] text' ('•' marks a list item).
    Statement ids in `bold` are shown as '- **[id]** text'."""
    out: list[str] = []
    current = None
    for s in statements:
        sec = s["section"]
        if sec != current:
            if out:
                out.append("")
            out.append(f"**{sec}**" if sec else "**(no section heading)**")
            current = sec
        sid = f"**[{s['statement_id']}]**" if s["statement_id"] in bold else f"[{s['statement_id']}]"
        out.append(f"- {sid} {'• ' if s['is_list_item'] else ''}{s['text']}")
    return out


def judge_prompt(judge: str) -> str:
    return f"{FILES['prompts']}/judge_{judge}.md"


def launch_message(judge: str, r: int, packet: str, output: str) -> str:
    """The message the orchestrator sends to start one judge on one packet (paths relative to the project root)."""
    head = (f"You are the {ROLE_TITLES[judge]} judge (judge id `{judge}`) of the ConsultTrace AI judge panel"
            + (f"; this is deliberation round {r} of {MAX_ROUNDS}." if r else "; this is round 0 (independent labelling)."))
    read = (f"Read {judge_prompt(judge)} completely and follow it exactly." if r == 0 else
            f"Read {judge_prompt(judge)} (your role, the rules and the guidelines), then {DELIBERATION_PROMPT} (this "
            "round's task and output format, which replace those of round 0).")
    return (f"{head} Work in the project root (the repository folder). {read} Your packet: {packet}. Write your answers "
            f"to {output}, then run `{VALIDATE_CMD.format(output=output)}` and fix every problem it reports until it "
            "says OK. Do not open, list or search any other file.")
