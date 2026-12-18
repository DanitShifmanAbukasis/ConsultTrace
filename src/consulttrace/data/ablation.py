"""Training-set construction for the final-milestone runs (amendment 2; docs/research_protocol_v2_1.md §8).

Pure Python and deterministic: no torch / mlx, and every random choice has its own seeded `random.Random` (string seeds
such as "shuffle:13" are hashed with SHA-512 by Python, so they do not depend on PYTHONHASHSEED). The realized training
sets can therefore be built, counted and unit-tested on CPU without training anything.

* L, look-alikes (registered primary 3, "size- and prior-matched", by removal). `filter_train(train, "L_without")` drops
  every planted look-alike (planted and not CRITICAL); `filter_train(train, "L_with")` drops as many randomly chosen
  non-planted negatives (`--match-seed`, 2026): same number of statements, same positives. Bio_ClinicalBERT trains on these
  statement sets. Qwen-LoRA is matched on its REALIZED training examples (`lora_realized`): the without-arm is the v1
  builder without the look-alikes (every positive + the seeded `other_frac` sample of the other statements); the with-arm
  keeps every positive, every planted look-alike and a seeded subset (`--match-seed`) of the without-arm's sampled
  negatives of size |sampled negatives| - |look-alikes| (nested: with = without with that many sampled negatives swapped
  for the look-alikes). Same examples, positives, iterations and validation sample in both arms.
* R, A1 relabelling: R1 drops the train statements with label_source kb_correction_v1; R2 drops as many randomly chosen
  other positives (`--match-seed`), stratified by CRITICAL subtype (a short subtype is taken whole and the shortfall drawn
  from the remaining other positives).
* S, cross-fit: configs/real_dev_folds.json = 2 folds of the 20 real_dev notes (stratified by specialty_group, seed 2026);
  `real_fold_rows` returns one fold's real_dev rows (never a real_test row) to add to training.
* D, LLM distillation (amendment 5): `load_pool_rows` reads the teacher-labelled pool rows
  (data/processed/pool_statements_<name>.jsonl, consulttrace.distill) behind a firewall (split "pool" only, no row of the
  80 annotated notes, every row labelled 0/1); they enter training through the same path as the S rows.
* Tuning: per-example loss weights on planted look-alikes of given types (BERT), oversampling of them (LoRA).
* Smoke runs: small deterministic subsamples, outputs under an explicit --out-root outside results/.

The v1 runs are reproduced exactly: the default arguments give the v1 statement set (BERT) and the v1 LoRA training file
(same rows, same order, same validation sample).

CLI (CPU only, reads the data, trains nothing):
    PYTHONPATH=src .venv/bin/python -m consulttrace.data.ablation counts [--synthetic-data PATH] [--seeds 13 14 15]
    PYTHONPATH=src .venv/bin/python -m consulttrace.data.ablation folds [--write | --check]
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import random
import re
from collections import Counter, defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
RESULTS = ROOT / "results"
SYNTHETIC_DEFAULT = "data/processed/synthetic_statements.jsonl"
FOLDS_FILE = ROOT / "configs" / "real_dev_folds.json"
FOLDS_SOURCE = "data/processed/real80_notes_meta.jsonl"
MATCH_SEED = 2026
FOLD_SEED = 2026
KB_SOURCE = "kb_correction_v1"
LOOKALIKE_TYPES = ("HISTORY", "RULED_OUT", "DONE_INPATIENT", "INPATIENT_PLAN")
HARD_TYPES = "INPATIENT_PLAN,DONE_INPATIENT"
TRAIN_FILTERS = ("", "no_distractors", "L_without", "L_with", "R1", "R2")
SMOKE_TRAIN, SMOKE_EVAL, SMOKE_LORA_ITERS = 300, 64, 5


# ---------------------------------------------------------------------------------------------------------------- io
def resolve(path: str | Path) -> Path:
    p = Path(path).expanduser()
    return p if p.is_absolute() else ROOT / p


def rel(path: Path) -> str:
    p = Path(path).resolve()
    return str(p.relative_to(ROOT)) if p.is_relative_to(ROOT) else str(p)


def load_jsonl(path: str | Path) -> list[dict]:
    with open(resolve(path), encoding="utf-8") as fh:
        return [json.loads(line) for line in fh if line.strip()]


def file_sha256(path: str | Path) -> str:
    h = hashlib.sha256()
    with open(resolve(path), "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def ids_sha256(rows: list[dict]) -> str:
    """SHA-256 of the ordered statement ids (duplicates included): two runs used the same rows in the same order iff equal."""
    return hashlib.sha256("\n".join(r["statement_id"] for r in rows).encode("utf-8")).hexdigest()


def out_root(path: str | None, smoke: bool) -> Path:
    """Root of every output (checkpoints/, predictions/, experiment_logs/): results/ by default. A smoke run must name its
    own root, outside results/."""
    if path is None:
        if smoke:
            raise SystemExit("--smoke needs --out-root (smoke outputs are never written into results/)")
        return RESULTS
    p = resolve(path).resolve()
    if smoke and p.is_relative_to(RESULTS.resolve()):
        raise SystemExit(f"--smoke: --out-root {p} is inside results/; choose a scratch folder")
    return p


def parse_types(spec: str) -> tuple[str, ...]:
    types = tuple(t.strip() for t in (spec or "").split(",") if t.strip())
    bad = [t for t in types if t not in LOOKALIKE_TYPES]
    if bad:
        raise SystemExit(f"unknown look-alike type(s) {bad}; allowed: {', '.join(LOOKALIKE_TYPES)}")
    return types


def split_rows(syn: list[dict], real: list[dict], syn_splits, real_splits, fallback_syn: list[dict] | None = None
               ) -> tuple[dict, list[str]]:
    """Evaluation rows per split. Synthetic test splits missing from `syn` (data v2 is train + dev only: "synthetic test
    splits stay v1") are taken from `fallback_syn`; returns the rows per split and the names of the borrowed splits."""
    by_split = {sp: [r for r in syn if r["split"] == sp] for sp in syn_splits}
    borrowed = []
    if fallback_syn is not None:
        for sp in syn_splits:
            if sp != "dev" and not by_split[sp]:
                by_split[sp] = [r for r in fallback_syn if r["split"] == sp]
                borrowed.append(sp)
    if not by_split.get("dev"):
        raise SystemExit("the synthetic data has no dev split (needed for model selection and thresholds)")
    by_split.update({sp: [r for r in real if r["split"] == sp] for sp in real_splits})
    return {k: v for k, v in by_split.items() if v}, borrowed


def load_data(synthetic_data: str, real_labels: str, syn_splits, real_splits) -> tuple[list[dict], dict, dict]:
    """A trainer's data: the synthetic rows, the evaluation rows per split and the provenance record (paths, SHA-256)."""
    syn_path = resolve(synthetic_data)
    real_path = ROOT / "data" / "processed" / f"real_statements_{real_labels}.jsonl"
    real_ok = real_path.exists()
    if not real_ok and real_splits:  # a public clone: the real statements hold MTSamples text and are withheld (README §4.8)
        import sys
        print(f"WARNING: {rel(real_path)} not found (withheld from the public repository; rebuild: README §4.8) -> "
              f"the real splits ({', '.join(real_splits)}) are not scored and no real-dev threshold is set", file=sys.stderr)
    syn, real = load_jsonl(syn_path), (load_jsonl(real_path) if real_ok else [])
    have = {r["split"] for r in syn}
    fallback = load_jsonl(SYNTHETIC_DEFAULT) if any(sp not in have for sp in syn_splits if sp != "dev") else None
    by_split, borrowed = split_rows(syn, real, syn_splits, real_splits, fallback)
    return syn, by_split, {"synthetic_data": rel(syn_path), "synthetic_sha256": file_sha256(syn_path),
                           "real_rows": rel(real_path) if real_ok else None,
                           "real_sha256": file_sha256(real_path) if real_ok else None,
                           "synthetic_splits_scored_from_v1": borrowed}


def smoke_eval(by_split: dict, seed: int) -> dict:
    """Smoke evaluation rows: <= SMOKE_EVAL per split; real_test is never scored in a smoke run (test firewall)."""
    return {sp: smoke_sample(rows, SMOKE_EVAL, seed) for sp, rows in by_split.items() if sp != "real_test"}


# ------------------------------------------------------------------------------------------------------- statements
def is_lookalike(r: dict) -> bool:
    """A planted look-alike: a statement generated as a typed non-critical distractor (planted, not CRITICAL)."""
    return bool(r.get("planted")) and not r["binary"]


def is_nonplanted_negative(r: dict) -> bool:
    return not r.get("planted") and not r["binary"]


def describe(rows: list[dict]) -> dict:
    n = len(rows)
    pos = sum(int(r["binary"]) for r in rows)
    la = Counter(r.get("type") for r in rows if is_lookalike(r))
    real = [r for r in rows if r.get("source") == "real"]
    return {"n": n, "n_pos": pos, "prior": round(pos / n, 6) if n else None, "n_planted_lookalike": sum(la.values()),
            "planted_lookalike_by_type": dict(sorted(la.items())),
            "n_nonplanted_negative": sum(1 for r in rows if is_nonplanted_negative(r) and r.get("source") != "real"),
            "n_kb_correction": sum(1 for r in rows if r.get("label_source") == KB_SOURCE),
            "n_real": len(real), "n_real_pos": sum(int(r["binary"]) for r in real),
            "n_unique_statements": len({r["statement_id"] for r in rows}), "ids_sha256": ids_sha256(rows)}


def r2_drop(train: list[dict], seed: int = MATCH_SEED) -> list[dict]:
    """R2: as many positives as R1 removes, from the other positives, stratified by CRITICAL subtype. Per subtype of the
    relabelled statements (sorted), a seeded sample of the same size from the other positives of that subtype; a subtype
    with too few is taken whole and the shortfall drawn from the remaining other positives."""
    need = Counter(r.get("subtype") for r in train if r.get("label_source") == KB_SOURCE)
    pool = [r for r in train if r["binary"] and r.get("label_source") != KB_SOURCE]
    by_sub = defaultdict(list)
    for r in pool:
        by_sub[r.get("subtype")].append(r)
    rng = random.Random(seed)
    chosen, short = [], 0
    for sub in sorted(need, key=lambda s: (s is None, str(s))):
        cand = by_sub.get(sub, [])
        k = min(need[sub], len(cand))
        chosen += rng.sample(cand, k)
        short += need[sub] - k
    if short:
        taken = {r["statement_id"] for r in chosen}
        rest = [r for r in pool if r["statement_id"] not in taken]
        if short > len(rest):
            raise ValueError(f"R2: {sum(need.values())} positives to drop but only {len(pool)} other positives")
        chosen += rng.sample(rest, short)
    return chosen


def filter_train(train: list[dict], name: str, match_seed: int = MATCH_SEED) -> tuple[list[dict], dict]:
    """Statement-level train filter; kept rows stay in their original order ("" = every statement, the v1 set)."""
    if name not in TRAIN_FILTERS:
        raise ValueError(f"unknown train filter {name!r}; choose from {TRAIN_FILTERS}")
    if name == "":
        drop = []
    elif name in ("no_distractors", "L_without"):
        drop = [r for r in train if is_lookalike(r)]
    elif name == "L_with":
        k = sum(is_lookalike(r) for r in train)
        neg = [r for r in train if is_nonplanted_negative(r)]
        if k > len(neg):
            raise ValueError(f"L_with: {k} look-alikes but only {len(neg)} non-planted negatives to drop")
        drop = random.Random(match_seed).sample(neg, k)
    elif name == "R1":
        drop = [r for r in train if r.get("label_source") == KB_SOURCE]
    else:
        drop = r2_drop(train, match_seed)
    gone = {r["statement_id"] for r in drop}
    kept = [r for r in train if r["statement_id"] not in gone]
    info = {"train_filter": name, "match_seed": match_seed if name in ("L_with", "R2") else None, "n_dropped": len(drop),
            "dropped_by_type": dict(sorted(Counter(r.get("type") for r in drop).items())),
            "dropped_positive_by_subtype": dict(sorted(Counter(str(r.get("subtype")) for r in drop if r["binary"]).items())),
            "dropped_ids_sha256": ids_sha256(sorted(drop, key=lambda r: r["statement_id"])), **describe(kept)}
    return kept, info


def example_weights(rows: list[dict], types, weight: float) -> list[float]:
    """Per-example loss weight: `weight` on planted look-alikes whose type is in `types`, 1 elsewhere (real rows: 1)."""
    types = set(types)
    return [float(weight) if is_lookalike(r) and r.get("type") in types else 1.0 for r in rows]


def bert_train_rows(train: list[dict], *, train_filter: str = "", match_seed: int = MATCH_SEED,
                    real_rows: list[dict] = ()) -> tuple[list[dict], dict]:
    """Bio_ClinicalBERT training statements: the filtered synthetic train, then the added real rows (plain concatenation)."""
    kept, finfo = filter_train(train, train_filter, match_seed)
    rows = kept + list(real_rows)
    return rows, {"filter": finfo, "final": describe(rows)}


# ------------------------------------------------------------------------------------------------------------ LoRA
def lora_iters(n_examples: int, epochs: float, batch_size: int) -> int:
    return max(1, math.ceil(epochs * n_examples / batch_size))


def v1_selection(train: list[dict], dev: list[dict], seed: int, other_frac: float, n_valid: int
                 ) -> tuple[list[dict], list[dict]]:
    """The v1 Qwen-LoRA builder on rows (unchanged): every positive, every planted statement and a seeded other_frac sample
    of the rest, shuffled; then the validation sample from synthetic dev; all from one random.Random(seed)."""
    rng = random.Random(seed)
    keep = [r for r in train if r["binary"] or r["planted"] or rng.random() < other_frac]
    rng.shuffle(keep)
    valid = rng.sample(dev, min(n_valid, len(dev)))
    return keep, valid


def _select(rows: list[dict], seed: int, other_frac: float) -> list[dict]:
    """The v1 selection step, in train order (no shuffle). Only non-planted negatives draw a random number, so dropping
    positives or planted look-alikes beforehand leaves the sampled negatives exactly as in v1."""
    rng = random.Random(seed)
    return [r for r in rows if r["binary"] or r["planted"] or rng.random() < other_frac]


def lora_real_selection(rows: list[dict], seed: int, other_frac: float) -> list[dict]:
    """Real rows through the builder: every positive, every non-OTHER look-alike type and a seeded other_frac of OTHER
    (real statements carry no `planted` flag; their annotated type plays its role)."""
    rng = random.Random(f"real:{seed}")
    return [r for r in rows if r["binary"] or r.get("type") in LOOKALIKE_TYPES or rng.random() < other_frac]


def lora_realized(train: list[dict], dev: list[dict], *, seed: int, other_frac: float, n_valid: int,
                  train_filter: str = "", match_seed: int = MATCH_SEED, oversample_types=(), oversample_factor: int = 1,
                  real_rows: list[dict] = ()) -> tuple[list[dict], list[dict], dict]:
    """Rows of the realized LoRA training set (training-file order), the validation rows and the counts.

    Defaults = the v1 builder exactly. Every other configuration uses the v1 validation sample of this seed (identical
    across arms) and a seeded shuffle of its own."""
    if oversample_factor < 1:
        raise ValueError("oversample_factor must be >= 1")
    v1_keep, valid = v1_selection(train, dev, seed, other_frac, n_valid)
    info = {"construction": "v1 builder", "train_filter": train_filter, "seed": seed, "other_frac": other_frac}
    if train_filter == "" and oversample_factor == 1 and not real_rows:
        rows = v1_keep
    elif train_filter == "no_distractors":  # legacy value, earlier code path: statement filter, then the v1 builder
        if oversample_factor > 1 or real_rows:
            raise ValueError("no_distractors is the legacy (unmatched) filter; use L_without for new runs")
        rows, valid = v1_selection(filter_train(train, "no_distractors")[0], dev, seed, other_frac, n_valid)
        info["construction"] = "legacy: no_distractors statements through the v1 builder (own validation sample)"
    else:
        if train_filter in ("L_without", "L_with"):
            if oversample_factor > 1:
                raise ValueError("oversampling is not combinable with the matched L arms")
            without = _select([r for r in train if not is_lookalike(r)], seed, other_frac)
            sampled_neg = [r for r in without if not r["binary"]]
            lookalikes = [r for r in train if is_lookalike(r)]
            info.update({"construction": f"L matched on realized examples ({train_filter})",
                         "without_arm_sampled_negatives": len(sampled_neg), "lookalikes": len(lookalikes),
                         "match_seed": match_seed})
            if train_filter == "L_without":
                synth = without
            else:
                k = len(sampled_neg) - len(lookalikes)
                if k < 0:
                    raise ValueError(f"L matching impossible: the without-arm samples {len(sampled_neg)} negatives, fewer "
                                     f"than the {len(lookalikes)} planted look-alikes (raise --other-frac)")
                fill = {r["statement_id"] for r in random.Random(match_seed).sample(sampled_neg, k)}
                synth = [r for r in train if r["binary"] or is_lookalike(r) or r["statement_id"] in fill]
                info["with_arm_fill_negatives"] = k
        else:
            kept, finfo = filter_train(train, train_filter, match_seed)
            synth = _select(kept, seed, other_frac)
            info["filter"] = finfo
            info["construction"] = "v1 builder selection" + (f" on the {train_filter} statements" if train_filter else "")
        extra = []
        if oversample_factor > 1:
            types = set(oversample_types)
            extra = [r for r in synth if is_lookalike(r) and r.get("type") in types for _ in range(oversample_factor - 1)]
            info.update({"oversample_types": sorted(types), "oversample_factor": oversample_factor,
                         "oversample_extra_examples": len(extra)})
        real = lora_real_selection(list(real_rows), seed, other_frac) if real_rows else []
        rows = synth + extra + real
        random.Random(f"shuffle:{seed}").shuffle(rows)
        info["validation"] = "v1 validation sample of this seed (identical across arms)"
    info.update({"examples": describe(rows), "n_valid": len(valid), "valid_ids_sha256": ids_sha256(valid)})
    return rows, valid, info


# ---------------------------------------------------------------------------------------------------- S: real folds
FOLD_RULE = ("notes = rows of data/processed/real80_notes_meta.jsonl with split == real_dev (note id and specialty_group "
             "only; no label is read). For each specialty_group in sorted order, its note ids are sorted and then shuffled "
             "with ONE random.Random(seed) shared across the groups (in that order); the concatenated list is dealt "
             "round-robin to folds 1, 2, 1, 2, ... and the deal continues across groups, so groups of odd size alternate "
             "their extra note. Code: consulttrace.data.ablation.make_real_dev_folds")


def make_real_dev_folds(note_groups: dict[str, str], seed: int = FOLD_SEED, k: int = 2) -> dict[str, int]:
    groups = defaultdict(list)
    for note, g in note_groups.items():
        groups[g].append(note)
    rng = random.Random(seed)
    order = []
    for g in sorted(groups):
        ids = sorted(groups[g])
        rng.shuffle(ids)
        order += ids
    return {note: i % k + 1 for i, note in enumerate(order)}


def folds_document(note_groups: dict[str, str], seed: int = FOLD_SEED, k: int = 2) -> dict:
    fold_of = make_real_dev_folds(note_groups, seed, k)
    return {"what": "Deterministic 2-fold split of the 20 real_dev notes for the S cross-fit (amendment 2 crossfit_S; "
                    "protocol v2.1 §8.5): a fold model adds the notes of one fold to synthetic train, its threshold is max-F2 "
                    "on the other fold",
            "rule": FOLD_RULE, "seed": seed, "k": k, "stratified_by": "specialty_group", "source": FOLDS_SOURCE,
            "folds": {str(f): sorted(n for n, x in fold_of.items() if x == f) for f in range(1, k + 1)},
            "notes": {n: {"fold": fold_of[n], "specialty_group": note_groups[n]} for n in sorted(note_groups)}}


def real_dev_note_groups(meta_path: str | Path = FOLDS_SOURCE) -> dict[str, str]:
    return {m["id"]: m["specialty_group"] for m in load_jsonl(meta_path) if m["split"] == "real_dev"}


def load_folds(path: str | Path = FOLDS_FILE) -> dict:
    doc = json.loads(resolve(path).read_text(encoding="utf-8"))
    groups = {n: v["specialty_group"] for n, v in doc["notes"].items()}
    if make_real_dev_folds(groups, doc["seed"], doc["k"]) != {n: v["fold"] for n, v in doc["notes"].items()}:
        raise SystemExit(f"{rel(resolve(path))}: the folds do not follow the rule stated in the file")
    return doc


def real_fold_rows(real_rows: list[dict], fold: int, folds_doc: dict) -> tuple[list[dict], dict]:
    """The real_dev rows of one fold's notes (to add to training) and the record of what was added."""
    notes = set(folds_doc["folds"][str(fold)])
    rows = [r for r in real_rows if r["note_id"] in notes]
    if any(r.get("split") != "real_dev" for r in rows):
        raise SystemExit("test firewall: a fold note has rows outside real_dev; only real_dev rows may enter training")
    missing = notes - {r["note_id"] for r in rows}
    if missing:
        raise SystemExit(f"fold {fold}: notes without rows in the label file: {sorted(missing)}")
    other = sorted(n for f, ns in folds_doc["folds"].items() if f != str(fold) for n in ns)
    return rows, {"fold": fold, "train_notes": sorted(notes), "heldout_notes": other, "n_rows": len(rows),
                  "n_pos": sum(int(r["binary"]) for r in rows), "by_type": dict(sorted(Counter(r.get("type") for r in rows).items()))}


def load_real_fold(fold: int, labels: str, folds_path: str | Path = FOLDS_FILE) -> tuple[list[dict], dict]:
    """--add-real-fold / --real-train-labels: the fold's rows from data/processed/real_statements_<labels>.jsonl."""
    lab = ROOT / "data" / "processed" / f"real_statements_{labels}.jsonl"
    if not lab.exists():
        raise SystemExit(f"{rel(lab)} does not exist (--real-train-labels {labels})")
    rows, info = real_fold_rows(load_jsonl(lab), fold, load_folds(folds_path))
    info.update({"labels": labels, "label_file": rel(lab), "label_sha256": file_sha256(lab),
                 "folds_file": rel(resolve(folds_path)), "folds_sha256": file_sha256(folds_path)})
    return rows, info


# ------------------------------------------------------------------------------------- D: teacher-labelled pool rows
POOL_SPLIT = "pool"
REAL80_NOTES = ROOT / "data" / "real" / "real80.jsonl"
REAL80_META = ROOT / "data" / "processed" / "real80_notes_meta.jsonl"
_ID_PREFIX = re.compile(r'^\{"(?:id|note_id)": "([^"]+)"')


def pool_label_path(name_or_path: str) -> Path:
    """--add-pool-labels: NAME -> data/processed/pool_statements_<NAME>.jsonl; a value ending in .jsonl is used as a path."""
    s = str(name_or_path)
    if s.endswith(".jsonl"):
        return resolve(s)
    if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_.\-]*", s):
        raise SystemExit(f"--add-pool-labels {s!r}: give a label-set name (data/processed/pool_statements_<NAME>.jsonl) "
                         "or a .jsonl path")
    return ROOT / "data" / "processed" / f"pool_statements_{s}.jsonl"


def annotated_note_ids(notes_path: str | Path = REAL80_NOTES, meta_path: str | Path = REAL80_META) -> set[str]:
    """Ids of the 80 annotated real notes: the id at the start of every line of data/real/real80.jsonl (a line is never
    JSON-parsed: test firewall) and of the text-free metadata file."""
    ids = set()
    for path in (notes_path, meta_path):
        p = resolve(path)
        if not p.exists():
            continue
        for line in open(p, encoding="utf-8"):
            if not line.strip():
                continue
            m = _ID_PREFIX.match(line)
            if not m:
                raise SystemExit(f"{rel(p)}: a line does not start with its id")
            ids.add(m.group(1))
    if not ids:
        raise SystemExit(f"no list of the annotated real notes ({rel(resolve(notes_path))}, {rel(resolve(meta_path))})")
    return ids


def pool_rows_firewall(rows: list[dict], annotated: set[str], source: str) -> None:
    """D firewall: only pool rows (split "pool"), none of an annotated real note (real_dev or real_test), each with a 0/1
    label; statement ids unique. SystemExit otherwise."""
    if not rows:
        raise SystemExit(f"{source}: no rows")
    bad = [r.get("statement_id") for r in rows if r.get("split") != POOL_SPLIT]
    if bad:
        raise SystemExit(f"firewall: {source} has {len(bad)} row(s) outside split {POOL_SPLIT!r}, e.g. {bad[:3]}; only pool "
                         "rows may be added with --add-pool-labels")
    leak = sorted({str(r.get("note_id")) for r in rows} & set(annotated))
    if leak:
        raise SystemExit(f"firewall: {source} has rows of {len(leak)} annotated real note(s), e.g. {leak[:3]}; no real_dev "
                         "or real_test note enters D")
    unlabelled = [r.get("statement_id") for r in rows if type(r.get("binary")) is not int or r["binary"] not in (0, 1)]
    if unlabelled:
        raise SystemExit(f"{source}: {len(unlabelled)} row(s) without a 0/1 label, e.g. {unlabelled[:3]} (the unlabelled "
                         "pool file is the teacher's input; train on the file written by consulttrace.distill.labels)")
    if len({r["statement_id"] for r in rows}) != len(rows):
        raise SystemExit(f"{source}: duplicate statement ids")


def load_pool_rows(name_or_path: str, annotated_ids=None) -> tuple[list[dict], dict]:
    """--add-pool-labels (D): the teacher-labelled pool rows (firewall-checked) and the record of what was added. They are
    appended to training like the S rows; thresholds stay as for v1 (every real_dev note)."""
    path = pool_label_path(name_or_path)
    if not path.exists():
        raise SystemExit(f"{rel(path)} does not exist (--add-pool-labels {name_or_path}; written by consulttrace.distill.labels)")
    rows = load_jsonl(path)
    annotated = annotated_note_ids() if annotated_ids is None else set(annotated_ids)
    pool_rows_firewall(rows, annotated, rel(path))
    return rows, {"labels": str(name_or_path), "label_file": rel(path), "label_sha256": file_sha256(path),
                  "n_rows": len(rows), "n_pos": sum(r["binary"] for r in rows), "n_notes": len({r["note_id"] for r in rows}),
                  "label_source": sorted({str(r.get("label_source")) for r in rows}),
                  "annotated_notes_checked": len(annotated)}


def pool_record(pool: dict | None) -> dict:
    """What a prediction folder says about a D model: the teacher-labelled pool rows it was trained on."""
    return {"pool_labels": pool} if pool else {}


def heldout_index(rows: list[dict], fold: dict | None) -> list[int]:
    """Indices of the rows outside the training fold (every row when no real fold was added): the real_dev rows on which
    an S model's threshold is chosen."""
    in_train = set(fold["train_notes"]) if fold else set()
    return [i for i, r in enumerate(rows) if r["note_id"] not in in_train]


def fold_record(fold: dict | None) -> dict:
    """What a prediction folder must say about an S model: its real_dev scores of these notes are in-sample."""
    if not fold:
        return {}
    return {"real_dev_in_training_notes": fold["train_notes"], "threshold_realdev_notes": fold["heldout_notes"]}


# ------------------------------------------------------------------------------------------------------------- smoke
def smoke_sample(rows: list[dict], n: int, seed: int, min_pos: int = 8) -> list[dict]:
    """Deterministic small subsample for smoke runs, stratified by the binary label with at least `min_pos` positives when
    available; original order kept."""
    if len(rows) <= n:
        return list(rows)
    rng = random.Random(f"smoke:{seed}")
    pos = [i for i, r in enumerate(rows) if r["binary"]]
    neg = [i for i, r in enumerate(rows) if not r["binary"]]
    k = min(len(pos), n, max(min_pos, round(n * len(pos) / len(rows))))
    idx = rng.sample(pos, k) + rng.sample(neg, min(len(neg), n - k))
    return [rows[i] for i in sorted(idx)]


# --------------------------------------------------------------------------------------------------------------- CLI
def counts_report(syn: list[dict], seeds=(13, 14, 15), other_frac: float = 0.25, n_valid: int = 800, batch_size: int = 16,
                  match_seed: int = MATCH_SEED) -> dict:
    train = [r for r in syn if r["split"] == "train"]
    dev = [r for r in syn if r["split"] == "dev"]
    bert = {f or "v1": filter_train(train, f, match_seed)[1] for f in ("", "L_without", "L_with", "R1", "R2")}
    lora = {}
    arms = (("v1", {}), ("L_without", {"train_filter": "L_without"}), ("L_with", {"train_filter": "L_with"}),
            ("R1", {"train_filter": "R1"}), ("R2", {"train_filter": "R2"}),
            ("T2os", {"oversample_types": parse_types(HARD_TYPES), "oversample_factor": 3}))
    for seed in seeds:
        for arm, kw in arms:
            rows, valid, info = lora_realized(train, dev, seed=seed, other_frac=other_frac, n_valid=n_valid,
                                              match_seed=match_seed, **kw)
            e = info["examples"]
            lora[f"{arm}_s{seed}"] = {"n_examples": e["n"], "n_pos": e["n_pos"], "prior": e["prior"],
                                      "n_planted_lookalike": e["n_planted_lookalike"],
                                      "n_nonplanted_negative": e["n_nonplanted_negative"],
                                      "iters_1_epoch": lora_iters(e["n"], 1.0, batch_size),
                                      "iters_2_epochs": lora_iters(e["n"], 2.0, batch_size),
                                      "valid_ids_sha256": info["valid_ids_sha256"][:12], "train_ids_sha256": e["ids_sha256"][:12]}
    return {"bert_statement_sets": bert, "lora_realized": lora}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    c = sub.add_parser("counts", help="realized L/R/T2 training-set counts (CPU, no training)")
    c.add_argument("--synthetic-data", default=SYNTHETIC_DEFAULT)
    c.add_argument("--seeds", type=int, nargs="+", default=[13, 14, 15])
    c.add_argument("--match-seed", type=int, default=MATCH_SEED)
    f = sub.add_parser("folds", help="the real_dev 2-fold split (configs/real_dev_folds.json)")
    g = f.add_mutually_exclusive_group()
    g.add_argument("--write", action="store_true", help="(re)write configs/real_dev_folds.json")
    g.add_argument("--check", action="store_true", help="exit 1 unless the file equals a fresh computation")
    a = ap.parse_args()
    if a.cmd == "counts":
        syn = load_jsonl(a.synthetic_data)
        rep = counts_report(syn, a.seeds, match_seed=a.match_seed)
        rep["synthetic_data"] = {"path": rel(resolve(a.synthetic_data)), "sha256": file_sha256(a.synthetic_data)}
        print(json.dumps(rep, indent=1))
        return
    doc = folds_document(real_dev_note_groups())
    text = json.dumps(doc, indent=1, ensure_ascii=False) + "\n"
    if a.write:
        FOLDS_FILE.write_text(text, encoding="utf-8")
        print(f"wrote {rel(FOLDS_FILE)}")
    elif a.check:
        same = FOLDS_FILE.exists() and FOLDS_FILE.read_text(encoding="utf-8") == text
        print("configs/real_dev_folds.json " + ("matches" if same else "DIFFERS from") + " a fresh computation")
        raise SystemExit(0 if same else 1)
    else:
        print(text)


if __name__ == "__main__":
    main()
