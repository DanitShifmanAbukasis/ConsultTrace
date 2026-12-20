"""Stage-2 dataset: (discharge letter, critical recommendation) pairs from the synthetic letters pilot.

* Letters: `data/synthetic/v1/letters/letters_raw.jsonl` (`consulttrace.gen.letters`). For each sampled note two letters
  exist ("complete" and "omission": 1-2 critical items silently left out); every (letter, critical item) pair carries a
  construction label PRESERVED / OMITTED and the result of a deterministic number/entity check (`check_pass`). A letter
  is kept only if all of its pairs pass the check (the generator's `valid` flag, re-derived here).
* Recommendation units. A detector judges a list of *units* against one letter:
    - oracle: one unit per gold critical item of the note, with the text of the note statement that carries it (the
      statement as written in the consult note, not the scenario sentence the letter writer saw);
    - end-to-end: one unit per statement a Stage-1 system predicted CRITICAL (stored `pred`), exact-duplicate texts
      merged. A unit carries the gold items of its statements; a unit without gold items is a Stage-1 false positive.
* Positives are OMITTED pairs. Notes keep their synthetic split; train notes have no Stage-1 predictions.
"""
from __future__ import annotations

import collections
import json
import re
import unicodedata
from dataclasses import dataclass, field
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
TEST_SPLITS = ("test_id", "test_ood_generator", "test_ood_specialty")
DEV_TRAIN_SPLITS = ("dev", "train")
SYNTHETIC_PRED_SPLITS = ("dev", "test_id", "test_ood_generator", "test_ood_specialty")
SUBSETS = {
    "all": None,
    "test": TEST_SPLITS,
    "dev_train": DEV_TRAIN_SPLITS,
    "dev": ("dev",),
    "train": ("train",),
    "test_id": ("test_id",),
    "test_ood_generator": ("test_ood_generator",),
    "test_ood_specialty": ("test_ood_specialty",),
}

_DASHES = re.compile("[\u2010-\u2015\u2212]")
_SPACES = re.compile("[\u00a0\u2007\u2009\u202f]")


def normalize_text(text: str) -> str:
    """Typographic normalisation only (dashes, no-break spaces, whitespace); numbers and words are untouched."""
    text = unicodedata.normalize("NFC", text or "")
    text = _DASHES.sub("-", _SPACES.sub(" ", text))
    return re.sub(r"\s+", " ", text).strip()


def read_jsonl(path: str | Path) -> list[dict]:
    with open(path, encoding="utf-8") as fh:
        return [json.loads(line) for line in fh if line.strip()]


@dataclass
class Letter:
    letter_id: str
    note_id: str
    variant: str                  # complete | omission
    split: str
    writer: str
    text: str
    status: dict[str, str]        # item_id -> PRESERVED | OMITTED
    entity: dict[str, str] = field(default_factory=dict)   # item_id -> KB entity (error analysis only)
    item_type: dict[str, str] = field(default_factory=dict)

    @property
    def omitted(self) -> set[str]:
        return {i for i, s in self.status.items() if s == "OMITTED"}


@dataclass
class Unit:
    """One recommendation judged against one letter."""
    unit_id: str
    text: str
    statement_ids: list[str]
    items: list[str]              # gold critical items carried (empty: a Stage-1 false positive)


def letter_from_row(row: dict) -> Letter:
    return Letter(letter_id=row["letter_id"], note_id=row["note_id"], variant=row["variant"], split=row["split"],
                  writer=row["writer"], text=row["letter"],
                  status={it["item_id"]: it["status"] for it in row["items"]},
                  entity={it["item_id"]: it.get("entity", "") for it in row["items"]},
                  item_type={it["item_id"]: it.get("type", "") for it in row["items"]})


def is_valid(row: dict) -> bool:
    """The generator's deterministic check: every pair of the letter passes (re-derived from `check_pass`)."""
    return bool(row["items"]) and all(it.get("check_pass") is True for it in row["items"])


def filter_letters(rows: list[dict]) -> tuple[list[Letter], dict]:
    """Keep letters whose every pair passes the deterministic check; return them and the filter counts."""
    mism = [r["letter_id"] for r in rows if "valid" in r and bool(r["valid"]) != is_valid(r)]
    if mism:
        raise ValueError(f"stored `valid` disagrees with the per-item checks for {len(mism)} letters, e.g. {mism[:3]}")
    kept = [letter_from_row(r) for r in rows if is_valid(r)]
    variants_by_note = collections.defaultdict(set)
    for lt in kept:
        variants_by_note[lt.note_id].add(lt.variant)

    def pairs(ls: list[Letter]) -> dict:
        n = sum(len(lt.status) for lt in ls)
        om = sum(len(lt.omitted) for lt in ls)
        return {"letters": len(ls), "notes": len({lt.note_id for lt in ls}), "pairs": n, "omitted_pairs": om,
                "preserved_pairs": n - om,
                "letters_complete": sum(lt.variant == "complete" for lt in ls),
                "letters_omission": sum(lt.variant == "omission" for lt in ls)}

    counts = {
        "letters_written": len(rows),
        "notes_written": len({r["note_id"] for r in rows}),
        "pairs_written": sum(len(r["items"]) for r in rows),
        "omitted_pairs_written": sum(it["status"] == "OMITTED" for r in rows for it in r["items"]),
        "pairs_failing_check": sum(not it.get("check_pass") for r in rows for it in r["items"]),
        "letters_failing_check": len(rows) - len(kept),
        "failing_letters_by_variant": dict(sorted(collections.Counter(r["variant"] for r in rows if not is_valid(r)).items())),
        "kept": pairs(kept),
        "notes_with_both_variants_kept": sum(v == {"complete", "omission"} for v in variants_by_note.values()),
        "notes_with_one_variant_kept": sum(len(v) == 1 for v in variants_by_note.values()),
        "kept_by_split": {sp: pairs([lt for lt in kept if lt.split == sp])
                          for sp in ("dev", "train", "test_id", "test_ood_generator", "test_ood_specialty")},
        "kept_by_writer": {w: pairs([lt for lt in kept if lt.writer == w]) for w in sorted({lt.writer for lt in kept})},
        "kept_letters_by_n_omitted": dict(sorted(collections.Counter(len(lt.omitted) for lt in kept).items())),
    }
    return kept, counts


def in_subset(split: str, subset: str) -> bool:
    allowed = SUBSETS[subset]
    return allowed is None or split in allowed


STATEMENT_FIELDS = ("statement_id", "note_id", "split", "section", "text", "binary", "type", "item_id", "planted")


def statement_index(statement_id: str) -> int:
    return int(statement_id.rsplit("#", 1)[1])


def load_note_statements(path: str | Path, note_ids: set[str]) -> dict[str, list[dict]]:
    """Statements of the given synthetic notes, in note order (only the fields Stage 2 needs)."""
    out: dict[str, list[dict]] = collections.defaultdict(list)
    with open(path, encoding="utf-8") as fh:
        for line in fh:
            s = json.loads(line)
            if s["note_id"] in note_ids:
                if s.get("source", "synthetic") != "synthetic":
                    raise ValueError("Stage 2 reads synthetic statements only")
                out[s["note_id"]].append({k: s.get(k) for k in STATEMENT_FIELDS})
    for sts in out.values():
        sts.sort(key=lambda s: statement_index(s["statement_id"]))
    return dict(out)


def check_note_consistency(letter: Letter, statements: list[dict]) -> None:
    """Every gold-critical statement belongs to a labelled item of the letter, and every item has a statement."""
    crit_items = {s["item_id"] for s in statements if s["binary"] == 1}
    if None in crit_items or not crit_items <= set(letter.status):
        raise ValueError(f"{letter.letter_id}: critical statements without a letter label: {crit_items - set(letter.status)}")
    missing = set(letter.status) - crit_items
    if missing:
        raise ValueError(f"{letter.letter_id}: letter items without a critical statement in the note: {missing}")


def gold_units(letter: Letter, statements: list[dict]) -> list[Unit]:
    """Oracle recommendations: one unit per gold critical item, in note order, text of its first statement."""
    check_note_consistency(letter, statements)
    by_item: dict[str, list[dict]] = collections.defaultdict(list)
    for s in statements:
        if s["binary"] == 1:
            by_item[s["item_id"]].append(s)
    units = [Unit(unit_id=item, text=normalize_text(sts[0]["text"]), statement_ids=[s["statement_id"] for s in sts],
                  items=[item]) for item, sts in by_item.items()]
    units.sort(key=lambda u: statement_index(u.statement_ids[0]))
    return units


def predicted_units(statements: list[dict], preds: dict[str, int]) -> list[Unit] | None:
    """End-to-end recommendations: statements predicted CRITICAL by Stage 1 (exact-duplicate texts merged).

    Returns None when the note has no Stage-1 predictions at all (train split)."""
    if not any(s["statement_id"] in preds for s in statements):
        return None
    units: dict[str, Unit] = {}
    for s in statements:
        if preds.get(s["statement_id"]) != 1:
            continue
        text = normalize_text(s["text"])
        key = text.casefold()
        u = units.get(key)
        if u is None:
            u = units[key] = Unit(unit_id=f"s{statement_index(s['statement_id'])}", text=text, statement_ids=[], items=[])
        u.statement_ids.append(s["statement_id"])
        if s["binary"] == 1 and s["item_id"] not in u.items:
            u.items.append(s["item_id"])
    return list(units.values())


def load_predictions(system: str, splits: tuple[str, ...] = SYNTHETIC_PRED_SPLITS,
                     pred_dir: str | Path = ROOT / "results" / "predictions") -> dict[str, int]:
    """Stored Stage-1 decisions (`pred`) of one system on the synthetic splits only."""
    out: dict[str, int] = {}
    for sp in splits:
        if sp not in SYNTHETIC_PRED_SPLITS:
            raise ValueError(f"Stage 2 reads synthetic prediction splits only, not {sp!r}")
        path = Path(pred_dir) / system / f"{sp}.jsonl"
        if not path.exists():
            raise FileNotFoundError(path)
        for r in read_jsonl(path):
            out[r["statement_id"]] = int(r["pred"])
    return out


def build_settings(letters: list[Letter], statements: dict[str, list[dict]],
                   predictions: dict[str, dict[str, int]]) -> dict[str, dict[str, list[Unit]]]:
    """setting -> letter_id -> units. 'oracle' covers every letter; 'e2e:<system>' only letters with predictions."""
    out: dict[str, dict[str, list[Unit]]] = {"oracle": {}}
    for lt in letters:
        out["oracle"][lt.letter_id] = gold_units(lt, statements[lt.note_id])
    for system, preds in predictions.items():
        units = {}
        for lt in letters:
            u = predicted_units(statements[lt.note_id], preds)
            if u is not None:
                units[lt.letter_id] = u
        out[f"e2e:{system}"] = units
    return out
