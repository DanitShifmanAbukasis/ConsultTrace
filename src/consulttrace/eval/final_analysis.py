"""Final-analysis runner: the REGISTERED final analysis (configs/primary_comparisons.yaml -> final_analysis +
final_analysis_amendment_1, operationalised by final_analysis_amendment_2) with the labels of the 5-judge AI panel as the
reference labels. Driven by
configs/final_analysis.yaml (systems and the comparisons the registration lists); the registered settings are fixed here.

Modes
  --dev-dry-run            everything on real_dev with the dev reference labels (labels.dev = panel_dev): thresholds AND
                           metrics on the same 20 notes, i.e. in-sample, and labelled so everywhere. No real_test file is
                           opened (the prediction reader refuses it). Tests the code and the configuration before the freeze.
                           Output: results/final/dev_dry_run/.
  (default)                the final analysis: thresholds on real_dev (labels.dev: the labels the systems were frozen with),
                           every comparison on real_test with labels.test (panel). Requires the test lock
                           (consulttrace.eval.test_lock, condition b: systems-freeze manifest + frozen test panel labels) and
                           that every prediction folder read is in results/final_freeze_manifest.json with unchanged
                           real_dev / real_test files. The registered sensitivity analyses (silver, panel_r0maj, unanimous
                           first-round votes, D25 subsets) are read inside this one authorised run, logged once in
                           logs/test_label_reads.jsonl. Output: results/final/.
  --choose-ablation-model  only the registered choice of the primary-3 model: the real_dev PR-AUC (labels.dev) of each trained
                           model's with-look-alikes arm ensemble (out-of-fold when cross-fitted); the higher wins (tie: LoRA).
                           Printed and recorded in results/final/ablation_model_choice.json; the final run checks that it
                           uses the recorded model.
  --choose-variants        only amendment 2's 'tuning' rule: the final variant of each trained model (a `best_of` system:
                           the candidate seed ensemble with the highest real_dev PR-AUC; ties: the earlier candidate, i.e.
                           v1, then simpler). Recorded in results/final/variant_choice.json, checked by the final run.

Systems (configs/final_analysis.yaml -> systems): `scored` (one prediction folder with scores), `members` (seed ensemble: the
per-statement MEAN of the members' scores), `pred_only` (prompted LLM: its answers, no threshold, no PR-AUC) or `crossfit`
(trained on synthetic + real_dev notes, 2-fold cross-fitting) or `best_of` (the final variant among candidate systems, see
--choose-variants), plus optional `exclude_notes_dev` (left out of that system's
real_dev evaluation, e.g. the two worked examples of the real-dev-shot Llama; default: the notes its folders' config.json
record as "excluded_note_ids" -> real_dev) and `synthetic` (its synthetic statement file).

Thresholds. One max-F2 threshold per scored system on its real_dev statements with the dev reference labels
(consulttrace.baselines.run_classic.best_f2_threshold), applied unchanged to real_test. Reported next to it: the
synthetic-dev threshold (max F2 of the same scores on synthetic dev; the members' synthetic dev scores are averaged like
their real scores) with the metrics at that operating point, and the threshold-free PR-AUC.
Cross-fitting (S systems). configs/real_dev_folds.json splits the real_dev notes in two; as there and in the training code
(`--add-real-fold k`), fold k's members were trained ON fold k's notes, so their held-out notes are the other fold's
(`fold_notes_are: held_out` declares the opposite convention). A real_dev statement is scored by the mean of the members of
the fold that held its note out (out-of-fold); that fold's threshold = max F2 on its held-out notes with its ensemble, and
real_dev predictions use the threshold of the fold that scored them (so real_dev is in-sample for the threshold, as for every
system). A real_test statement is scored by the mean over ALL fold members and thresholded at the mean of the two fold
thresholds. PR-AUC on real_dev pools the out-of-fold scores. When a member's config.json records its training / held-out notes
(`real_dev_in_training_notes`, `threshold_realdev_notes`), they must agree with the fold file (else the system is unavailable).

Metrics per system, split and operating point: recall, precision, F1, F2, F3, PR-AUC, note-level complete capture (share of
the notes with >= 1 reference CRITICAL in which every reference CRITICAL is flagged), false positives per note and by
reference type, recall by CRITICAL subtype, confusion matrix (6 reference types x predicted CRITICAL / not) and note-level
bootstrap 95% intervals (2,000 resamples, seed 0) of recall, precision, F1 and F2 (consulttrace.eval.metrics.compute).
Comparisons: note-level paired bootstrap (consulttrace.eval.compare.paired; 2,000 resamples, seed 0) of the differences
A - B in recall / precision / F1 / F2; primaries at the Bonferroni level 1 - 0.05/3 (98.33%), decided on F2: "A better" /
"B better" only if the interval lies entirely above / below 0, otherwise "no significant difference detected" (never
equivalence); secondaries at 95% (exploratory). Paired PR-AUC differences: consulttrace.eval.sensitivity.paired_pr_auc (95%).
Sensitivity (never changes a primary decision): the primaries rerun (a) with silver labels and (b) with the panel's
first-round majority labels (thresholds re-chosen on that label set's real_dev labels, and with the main thresholds kept),
(c) on the statements whose first-round panel vote was unanimous, and (d) on the registered D25 subsets (membership from the
silver provenance, consulttrace.eval.sensitivity.build_provenance; scored against the reference labels; 95% intervals).
Also: agreement of the reference labels with silver per split (the registered "human-silver agreement" secondary).

Output (results/final/ or results/final/dev_dry_run/): final_analysis.json, tables/*.csv, summary.md.
final_analysis.json, schema_version 1 (keys in this order):
  schema_version, what, mode ("final" | "dev_dry_run"), created (Israel time), registered, evaluation_split
  ("real_test" | "real_dev"), in_sample (true in the dry run), notes [str],
  settings {metric, beta, n_boot, seed, bootstrap_unit, family_alpha, n_primary, primary_level, secondary_level,
            threshold_rule, ensemble_rule, crossfit_rule}
  inputs {config {path, sha256}, git_head, labels {dev, test, ...: {set, path, sha256, n_statements, n_notes, n_critical,
          splits}}, prediction_files {relative path: sha256}, synthetic_files {...}, fold_files {...}, freeze_manifest
          {path, sha256, created_at, n_folders_checked} | null, test_lock str | null}
  systems {name: {label, kind ("scored"|"ensemble"|"pred_only"|"crossfit"), prediction_dirs [..], available, reason,
          excluded_dev_notes [..], excluded_dev_notes_source ("configuration (exclude_notes_dev)" | "config.json
          excluded_note_ids" | null), thresholds {real_dev, real_dev_by_fold, real_test_applied, synthetic_dev,
          synthetic_dev_config, synthetic_dev_note}, checks [..], [crossfit: folds {k: [..]}, fold_notes_are],
          metrics {split: {in_sample_threshold, n_notes, n_statements, n_critical, pr_auc,
                           operating_points {"real_dev_threshold" | "synthetic_dev_threshold" | "answers": METRICS}}}}}
     METRICS = metrics.compute's keys (n_statements, n_critical, n_pred_critical, tp, fp, fn, precision, recall, f1, f2,
               pr_auc, fp_by_type {type: {fp, n, rate, ci95}}, n_notes, note_complete_capture, fp_per_note, ci95 {recall,
               precision, f1, f2}) + f3, n_notes_with_critical, n_notes_complete, recall_by_subtype {subtype: {n, tp,
               recall, ci95}}, confusion {reference type: {pred_critical, pred_not_critical}}, bootstrap {unit, n, seed}
  primary_3_model_choice {rule, labels, candidates {model: {with, without, pr_auc_real_dev, cross_fitted, without_available,
          reason}}, chosen, tie_break, tied, record {path, chosen, matches} | null}
  variant_choice {best_of system: {rule, labels, candidates {system: {pr_auc_real_dev, reason}}, chosen, record | null}}
     (the best_of system itself appears under `systems` as the chosen candidate, labelled "<label> (= <candidate>)")
  primary [ {id, question, a, b, a_label, b_label, split, in_sample, metric, level, operating_point, available, reason,
             result COMPARISON, decision ("a_better" | "b_better" | "no_significant_difference"), decision_text,
             reported_next_to_it {synthetic_dev_threshold COMPARISON | null, pr_auc PR_AUC | null}} ]
     COMPARISON = {n_notes, n_statements, n_critical, a {recall, precision, f1, f2}, b {...},
                   delta {metric: {value, ci95, p_a_not_better[, ci_primary]}}}
     PR_AUC = paired_pr_auc's dict {n_notes, n_statements, a_pr_auc, b_pr_auc, delta_pr_auc {value, ci95}}
  secondary [ {a, b, a_label, b_label, question, split, in_sample, level, available, reason, result COMPARISON,
               direction (95% interval; exploratory), pr_auc PR_AUC | null} ]
  sensitivity {label_sets {name: {available, reason, dev_labels, eval_labels, thresholds {system: {...}},
                                  thresholds_rechosen [PRIMARY], thresholds_fixed [PRIMARY]}},
               unanimous_r0 {available, reason, n_statements, n_critical, n_notes, primaries [PRIMARY]},
               d25_subsets {available, reason, subsets {name: {definition, metric, n_statements, n_critical, n_notes,
                                                               primaries [PRIMARY]}}}}
     (PRIMARY = a primary record as above, without reported_next_to_it)
  label_agreement {split: {n, binary_agreement, kappa_binary, six_way_agreement, kappa_six_way, n_critical_reference,
                           n_critical_silver, confusion {reference label: {silver label: n}}}}
  dev_label_consistency {n, n_differ, examples} | null   (final mode: labels.dev vs the real_dev rows of labels.test)
  warnings [str]

Usage:
  PYTHONPATH=src .venv/bin/python -m consulttrace.eval.final_analysis --dev-dry-run [--dev-labels panel_dev] [--n-boot 2000]
  PYTHONPATH=src .venv/bin/python -m consulttrace.eval.final_analysis --choose-ablation-model
  PYTHONPATH=src .venv/bin/python -m consulttrace.eval.final_analysis            # final mode (after the freeze + test labels)
"""
from __future__ import annotations

import argparse
import collections
import csv
import json
import math
import subprocess
from dataclasses import dataclass, field, replace
from pathlib import Path

import numpy as np
import yaml
from sklearn.metrics import average_precision_score

from consulttrace.baselines.run_classic import best_f2_threshold
from consulttrace.data.build import check_labels
from consulttrace.eval import metrics as M
from consulttrace.eval import test_lock
from consulttrace.eval.compare import paired
from consulttrace.eval.sensitivity import paired_pr_auc

ROOT = Path(__file__).resolve().parents[3]
CONFIG = Path("configs/final_analysis.yaml")
OUT_FINAL = Path("results/final")
OUT_DRY = OUT_FINAL / "dev_dry_run"
CHOICE_RECORD = OUT_FINAL / "ablation_model_choice.json"
VARIANT_RECORD = OUT_FINAL / "variant_choice.json"
DEV, TEST, SYN_DEV = "real_dev", "real_test", "dev"
SCHEMA_VERSION = 1
N_BOOT, SEED = 2000, 0                       # registered: 2,000 note-level resamples, seed 0
FAMILY_ALPHA, N_PRIMARY = 0.05, 3            # registered: Bonferroni over the 3 primaries
PRIMARY_LEVEL = 1 - FAMILY_ALPHA / N_PRIMARY
SECONDARY_LEVEL = 0.95
METRIC = "f2"
MAIN_OP, SYN_OP, ANSWERS = "real_dev_threshold", "synthetic_dev_threshold", "answers"
TYPES = ("CRITICAL", "HISTORY", "RULED_OUT", "DONE_INPATIENT", "INPATIENT_PLAN", "OTHER")
SUBTYPES = ("MED_START", "MED_CHANGE", "FOLLOW_UP_TEST", "FOLLOW_UP_VISIT", "MONITORING", "RESTRICTION")
SOURCE_KEYS = ("scored", "members", "pred_only", "crossfit", "best_of")
SYSTEM_KEYS = {"label", "exclude_notes_dev", "synthetic", *SOURCE_KEYS}
TRAIN_NOTE_KEYS = ("real_dev_in_training_notes", "real_dev_train_notes", "train_real_dev_notes", "train_real_notes")
HELDOUT_NOTE_KEY = "threshold_realdev_notes"   # data.ablation.fold_record: the notes an S model's threshold is chosen on
D25 = {"without_a1_decided": "every statement except those whose silver label was decided by adjudication rule A1",
       "both_annotators_critical": "the reference CRITICAL statements that BOTH blind annotators (A, B) labelled CRITICAL",
       "adjudication_decided_positives": "the other reference CRITICAL statements (not both annotators CRITICAL)",
       "screened_yes_notes": "only the notes the screening agent marked 'yes' (not 'maybe')",
       "without_uncertain": "every statement except those whose silver label is flagged uncertain"}
POSITIVE_ONLY = ("both_annotators_critical", "adjudication_decided_positives")


class Unavailable(Exception):
    """A system or comparison that cannot be computed from the files present (reported, never scored as zero)."""


class LabelError(Exception):
    pass


def _jsonl(path) -> list[dict]:
    with open(path, encoding="utf-8") as fh:
        return [json.loads(line) for line in fh if line.strip()]


def _rel(path, root: Path) -> str:
    p = Path(path).resolve()
    try:
        return p.relative_to(root.resolve()).as_posix()
    except ValueError:
        return p.name


def _abs(path, root: Path) -> Path:
    p = Path(path)
    return p if p.is_absolute() else root / p


def _git_head(root: Path) -> str | None:
    try:
        r = subprocess.run(["git", "rev-parse", "HEAD"], cwd=root, capture_output=True, text=True, timeout=10)
    except (OSError, subprocess.SubprocessError):
        return None
    return r.stdout.strip() or None if r.returncode == 0 else None


# ----------------------------------------------------------------------------------------------------------------- config
@dataclass
class Spec:
    name: str
    label: str
    kind: str                                   # scored | ensemble | pred_only | crossfit
    folders: list[str]                          # every prediction folder (members; fold members)
    folds: dict[str, list[str]]                 # crossfit: fold id -> its members (trained on that fold's notes by default)
    fold_file: str | None
    fold_notes_are: str                         # training (default: data.ablation convention) | held_out
    exclude_dev: frozenset | None               # None: not in the configuration -> the folders' recorded exclusions
    synthetic: str | None
    configured: bool
    exclude_source: str | None = None
    candidates: list = field(default_factory=list)   # best_of: the candidate systems, simplest first

    @property
    def scored(self) -> bool:
        return self.kind != "pred_only"


def parse_spec(name: str, d, cfg: dict) -> Spec:
    if not isinstance(d, dict):
        raise SystemExit(f"systems.{name}: expected a mapping")
    unknown = set(d) - SYSTEM_KEYS
    if unknown:
        raise SystemExit(f"systems.{name}: unknown key(s) {sorted(unknown)} (allowed: {sorted(SYSTEM_KEYS)})")
    keys = [k for k in SOURCE_KEYS if k in d]
    if len(keys) != 1:
        raise SystemExit(f"systems.{name}: needs exactly one of {SOURCE_KEYS} (found {keys})")
    key, val = keys[0], d[keys[0]]
    folds, fold_file, fold_notes_are = {}, None, "training"
    if key in ("scored", "pred_only"):
        if val is not None and not isinstance(val, str):
            raise SystemExit(f"systems.{name}.{key}: expected one prediction folder name")
        kind, folders = key, ([val] if val else [])
    elif key in ("members", "best_of"):
        val = val or []
        if not isinstance(val, list) or not all(isinstance(x, str) for x in val):
            raise SystemExit(f"systems.{name}.{key}: expected a list of names")
        if key == "best_of":
            if len(set(val)) != len(val):
                raise SystemExit(f"systems.{name}.best_of: a candidate is listed twice")
            return Spec(name=name, label=str(d.get("label") or name), kind="best_of", folders=[], folds={}, fold_file=None,
                        fold_notes_are="training", exclude_dev=None, synthetic=None, configured=bool(val), candidates=list(val))
        kind, folders = "ensemble", list(val)
    else:
        val = val or {}
        if not isinstance(val, dict) or set(val) - {"folds", "fold_file", "fold_notes_are"}:
            raise SystemExit(f"systems.{name}.crossfit: expected {{folds, fold_file, fold_notes_are}}")
        folds = {str(k): list(v or []) for k, v in (val.get("folds") or {}).items()}
        fold_file = val.get("fold_file")
        fold_notes_are = val.get("fold_notes_are") or "training"
        if fold_notes_are not in ("held_out", "training"):
            raise SystemExit(f"systems.{name}.crossfit.fold_notes_are: 'held_out' or 'training'")
        kind, folders = "crossfit", [f for v in folds.values() for f in v]
    if len(set(folders)) != len(folders):
        raise SystemExit(f"systems.{name}: a prediction folder is listed twice")
    configured = bool(folders) and (kind != "crossfit" or (len(folds) >= 2 and all(folds.values())))
    return Spec(name=name, label=str(d.get("label") or name), kind=kind, folders=folders, folds=folds,
                fold_file=fold_file or cfg.get("fold_file"), fold_notes_are=fold_notes_are,
                exclude_dev=frozenset(d["exclude_notes_dev"]) if d.get("exclude_notes_dev") is not None else None,
                synthetic=d.get("synthetic") or cfg.get("synthetic_statements"), configured=configured)


def load_config(path: Path) -> tuple[dict, dict[str, Spec]]:
    if not path.exists():
        raise SystemExit(f"{path} not found")
    cfg = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
    for k in ("labels", "systems", "primary"):
        if k not in cfg:
            raise SystemExit(f"{path.name}: missing `{k}`")
    if not cfg["labels"].get("dev") or not cfg["labels"].get("test"):
        raise SystemExit(f"{path.name}: labels.dev and labels.test are required")
    specs = {str(n): parse_spec(str(n), d, cfg) for n, d in cfg["systems"].items()}

    def known(n, where):
        if n not in specs:
            raise SystemExit(f"{path.name}: {where} names system {n!r}, which is not defined under `systems`")
    for n, sp in specs.items():
        for c in sp.candidates:
            known(c, f"systems.{n}.best_of")
            if specs[c].kind == "best_of":
                raise SystemExit(f"{path.name}: systems.{n}.best_of names {c!r}, itself a best_of system")
    prim = cfg["primary"]
    if len(prim) != N_PRIMARY:
        raise SystemExit(f"{path.name}: the registration has {N_PRIMARY} primaries, the configuration {len(prim)}")
    for p in prim:
        if "look_alikes" in p:
            for model, arms in p["look_alikes"].items():
                if set(arms) != {"with", "without"}:
                    raise SystemExit(f"{path.name}: primary {p.get('id')}: look_alikes.{model} needs `with` and `without`")
                known(arms["with"], f"primary {p.get('id')}")
                known(arms["without"], f"primary {p.get('id')}")
            if p.get("tie", "lora") not in p["look_alikes"]:
                raise SystemExit(f"{path.name}: primary {p.get('id')}: tie {p.get('tie')!r} is not a candidate model")
        else:
            known(p["a"], f"primary {p.get('id')}")
            known(p["b"], f"primary {p.get('id')}")
        for n in ([p["a"], p["b"]] if "look_alikes" not in p else [x for arms in p["look_alikes"].values() for x in arms.values()]):
            if specs[n].kind == "best_of":
                raise SystemExit(f"{path.name}: primary {p.get('id')} names {n!r}, a best_of system (the primaries are fixed)")
    sec = cfg.get("secondary") or {}
    if sec.get("comparator"):
        known(sec["comparator"], "secondary.comparator")
    for v, v1 in (sec.get("variants") or {}).items():
        known(v, "secondary.variants")
        known(v1, "secondary.variants")
    for pr in sec.get("pairs") or []:
        a, b = pr if isinstance(pr, (list, tuple)) else str(pr).split(":")
        known(a, "secondary.pairs")
        known(b, "secondary.pairs")
    for name in (cfg.get("sensitivity") or {}).get("d25_subsets") or []:
        if name not in D25:
            raise SystemExit(f"{path.name}: unknown D25 subset {name!r} (registered: {list(D25)})")
    return cfg, specs


# -------------------------------------------------------------------------------------------------------------- references
def statement_meta(root: Path) -> dict:
    """{statement_id: {note_id, split, specialty_group}} of the 4,592 real statements (the silver statement file or its
    text-free copy: ids and metadata only)."""
    proc = root / "data" / "processed"
    p = proc / "real_statements_silver.jsonl"
    p = p if p.exists() else proc / "real_statements_silver_notext.jsonl"
    if not p.exists():
        raise SystemExit("no real statement file (data/processed/real_statements_silver[_notext].jsonl)")
    return {r["statement_id"]: {"note_id": r["note_id"], "split": r["split"], "specialty_group": r.get("specialty_group")}
            for r in _jsonl(p)}


def load_reference(label_set: str, splits, root: Path, meta: dict | None = None) -> tuple[dict, dict]:
    """Reference labels {split: {statement_id: row}} for `splits`, read from data/real/labels/real80_<label_set>.jsonl and
    checked like data.build does (a full set labels every statement; a dev-only set whole real_dev notes), plus a summary.
    Row: statement_id, note_id, split, binary, type, subtype, uncertain, unanimous_r0, specialty_group, label_source."""
    path = root / "data" / "real" / "labels" / f"real80_{label_set}.jsonl"
    if not path.exists():
        raise LabelError(f"{_rel(path, root)} not found")
    meta = meta if meta is not None else statement_meta(root)
    rows = _jsonl(path)
    try:
        labels, warnings = check_labels(label_set, rows, {s: {"note_id": m["note_id"], "split": m["split"]}
                                                          for s, m in meta.items()})
    except SystemExit as e:
        raise LabelError(str(e)) from None
    out = {sp: {} for sp in splits}
    for sid, lab in labels.items():
        m = meta[sid]
        if m["split"] in out:
            out[m["split"]][sid] = {"statement_id": sid, "note_id": m["note_id"], "split": m["split"],
                                    "binary": int(lab["label"] == "CRITICAL"), "type": lab["label"],
                                    "subtype": lab.get("subtype") if lab["label"] == "CRITICAL" else None,
                                    "uncertain": lab.get("uncertain"), "unanimous_r0": lab.get("unanimous_r0"),
                                    "specialty_group": m.get("specialty_group"),
                                    "label_source": f"{label_set}:{lab.get('source', '')}"}
    info = {"set": label_set, "path": _rel(path, root), "sha256": test_lock.sha256_file(path), "n_rows_in_file": len(rows),
            "splits": {sp: {"n_statements": len(r), "n_notes": len({g['note_id'] for g in r.values()}),
                            "n_critical": sum(g["binary"] for g in r.values())} for sp, r in out.items()},
            "warnings": warnings[:20]}
    return out, info


# ------------------------------------------------------------------------------------------------------------- predictions
class PredStore:
    """Reads results/predictions/<folder>/<split>.jsonl. A split outside `allowed` is refused (the test firewall: the dry run
    never opens a real_test file); every file read is recorded with its SHA-256."""

    def __init__(self, root: Path, allowed):
        self.root, self.allowed = root, set(allowed)
        self.cache: dict = {}
        self.files: dict[str, str] = {}

    def folder(self, name: str) -> Path:
        return self.root / "results" / "predictions" / name

    def rows(self, name: str, split: str) -> dict:
        if split not in self.allowed:
            raise RuntimeError(f"test firewall: {split} predictions may not be read in this mode")
        key = (name, split)
        if key not in self.cache:
            f = self.folder(name) / f"{split}.jsonl"
            if not f.exists():
                raise Unavailable(f"{name}: no {split}.jsonl")
            rows = {}
            for r in _jsonl(f):
                if r["statement_id"] in rows:
                    raise Unavailable(f"{name}/{split}.jsonl: statement {r['statement_id']} appears twice")
                rows[r["statement_id"]] = r
            self.cache[key] = rows
            self.files[_rel(f, self.root)] = test_lock.sha256_file(f)
        return self.cache[key]

    def config(self, name: str) -> dict:
        p = self.folder(name) / "config.json"
        return json.loads(p.read_text(encoding="utf-8")) if p.exists() else {}

    def synthetic_source(self, name: str) -> str | None:
        """The folder holding a system's synthetic dev predictions: <folder> or, for '<name>@realdev', <name>."""
        for cand in (name, name.split("@")[0]):
            if (self.folder(cand) / f"{SYN_DEV}.jsonl").exists():
                return cand
        return None


class SynLabels:
    """Synthetic dev labels {statement_id: 0/1} per synthetic statement file (cached)."""

    def __init__(self, root: Path):
        self.root = root
        self.cache: dict = {}
        self.files: dict[str, str] = {}

    def get(self, path) -> dict | None:
        if not path:
            return None
        p = _abs(path, self.root)
        if not p.exists():
            return None
        if p not in self.cache:
            self.cache[p] = {r["statement_id"]: int(r["binary"]) for r in _jsonl(p) if r.get("split") == SYN_DEV}
            self.files[_rel(p, self.root)] = test_lock.sha256_file(p)
        return self.cache[p]


def load_folds(path, root: Path, files: dict | None = None) -> dict[str, set]:
    """{fold id: set of real_dev note ids} from the fold file: {"folds": {"1": [...], "2": [...]}}, {"1": [...], ...} or a
    list of lists."""
    p = _abs(path, root)
    if not p.exists():
        raise Unavailable(f"fold file {path} not found")
    d = json.loads(p.read_text(encoding="utf-8"))
    d = d.get("folds", d) if isinstance(d, dict) else d
    if isinstance(d, list):
        d = {str(i + 1): v for i, v in enumerate(d)}
    folds = {str(k): set(v) for k, v in d.items() if isinstance(v, list)}
    if len(folds) < 2:
        raise Unavailable(f"fold file {path}: fewer than 2 folds")
    seen = [n for v in folds.values() for n in v]
    if len(seen) != len(set(seen)):
        raise Unavailable(f"fold file {path}: a note is in more than one fold")
    if files is not None:
        files[_rel(p, root)] = test_lock.sha256_file(p)
    return folds


# ----------------------------------------------------------------------------------------------------------------- systems
@dataclass
class Built:
    spec: Spec
    available: bool = False
    reason: str | None = None
    scores: dict = field(default_factory=dict)      # split -> {statement_id: score} (scored kinds)
    answers: dict = field(default_factory=dict)     # split -> {statement_id: pred} (pred_only)
    preds: dict = field(default_factory=dict)       # operating point -> split -> {statement_id: pred} (scored kinds)
    thresholds: dict = field(default_factory=dict)
    checks: list = field(default_factory=list)

    def op_preds(self, op: str, split: str) -> dict | None:
        """Predictions at an operating point; a prompted LLM's answers stand at every operating point."""
        if not self.spec.scored:
            return self.answers.get(split)
        return self.preds.get(op, {}).get(split)

    def split_scores(self, split: str) -> dict | None:
        return self.scores.get(split) if self.spec.scored else None


def _note(row: dict, sid: str) -> str:
    return row.get("note_id") or sid.split("#")[0]


def mean_scores(rows_list: list[dict], names: list[str], split: str) -> dict:
    """Per-statement mean of the members' scores; the members must score exactly the same statements."""
    ids = set(rows_list[0])
    for n, r in zip(names[1:], rows_list[1:]):
        if set(r) != ids:
            raise Unavailable(f"{n}/{split}.jsonl does not score the same statements as {names[0]}/{split}.jsonl")
    out = {}
    for sid in ids:
        vals = [r[sid].get("score") for r in rows_list]
        if any(v is None for v in vals):
            raise Unavailable(f"{split}: statement {sid} has no score (a prompted LLM is configured with pred_only)")
        out[sid] = float(np.mean(vals))
    return out


def choose_threshold(scores: dict, ref: dict) -> float:
    """Max-F2 threshold (run_classic.best_f2_threshold) on the statements that have both a score and a reference label."""
    ids = sorted(s for s in ref if s in scores)
    if not ids:
        raise Unavailable("no real_dev statement has both a score and a reference label")
    y = np.array([ref[s]["binary"] for s in ids], dtype=int)
    if y.sum() == 0:
        raise Unavailable("no reference CRITICAL statement among its real_dev statements: no threshold")
    return float(best_f2_threshold(np.array([scores[s] for s in ids], dtype=float), y))


def _drop_excluded(d: dict, rows: dict, exclude) -> dict:
    return {sid: v for sid, v in d.items() if _note(rows.get(sid, {}), sid) not in exclude} if exclude else d


def _build_pred_only(b: Built, store: PredStore, splits) -> None:
    f = b.spec.folders[0]
    for sp in splits:
        rows = store.rows(f, sp)
        ans = {sid: int(r["pred"]) for sid, r in rows.items()}
        b.answers[sp] = _drop_excluded(ans, rows, b.spec.exclude_dev) if sp == DEV else ans


def _build_scored(b: Built, store: PredStore, refs: dict, splits) -> None:
    for sp in splits:
        rows_list = [store.rows(f, sp) for f in b.spec.folders]
        sc = mean_scores(rows_list, b.spec.folders, sp)
        b.scores[sp] = _drop_excluded(sc, rows_list[0], b.spec.exclude_dev) if sp == DEV else sc
    t = choose_threshold(b.scores[DEV], refs[DEV])
    b.thresholds.update({"real_dev": t, "real_dev_by_fold": None, "real_test_applied": t if TEST in splits else None})
    b.preds[MAIN_OP] = {sp: {sid: int(v >= t) for sid, v in sc.items()} for sp, sc in b.scores.items()}


def _build_crossfit(b: Built, store: PredStore, refs: dict, splits, root: Path, files: dict) -> None:
    spec = b.spec
    fold_notes = load_folds(spec.fold_file, root, files)
    if set(fold_notes) != set(spec.folds):
        raise Unavailable(f"crossfit folds {sorted(spec.folds)} do not match the fold file's {sorted(fold_notes)}")
    every = set().union(*fold_notes.values())
    held = {k: (fold_notes[k] if spec.fold_notes_are == "held_out" else every - fold_notes[k]) for k in spec.folds}
    if sum(len(v) for v in held.values()) != len(set().union(*held.values())):
        raise Unavailable("the held-out note sets of the folds overlap")
    dev_notes = {g["note_id"] for g in refs[DEV].values()} - spec.exclude_dev
    uncovered = sorted(dev_notes - set().union(*held.values()))
    if uncovered:
        raise Unavailable(f"{len(uncovered)} real_dev note(s) are held out by no fold, e.g. {uncovered[:3]}")
    for k, members in spec.folds.items():
        for f in members:
            cfg = store.config(f)
            trained = next((cfg[key] for key in TRAIN_NOTE_KEYS if key in cfg), None)
            if isinstance(trained, dict):  # {split: [note ids]}
                trained = trained.get(DEV)
            if trained is None:
                b.checks.append(f"{f}: its config.json lists no real_dev training notes (fold {k} hold-out not verifiable)")
                continue
            overlap = sorted(set(trained) & held[k])
            if overlap:
                raise Unavailable(f"{f} was trained on {len(overlap)} note(s) of its held-out fold {k}, e.g. {overlap[:3]}")
            recorded = cfg.get(HELDOUT_NOTE_KEY)
            if recorded is not None and set(recorded) != held[k]:
                raise Unavailable(f"{f}: its config.json {HELDOUT_NOTE_KEY} {sorted(recorded)} are not fold {k}'s held-out notes "
                                  f"{sorted(held[k])} (check fold_notes_are)")
            b.checks.append(f"{f}: trained on none of fold {k}'s held-out notes (config.json)")
    dev, fold_of, t_fold = {}, {}, {}
    for k in sorted(spec.folds):
        members = spec.folds[k]
        rows_list = [store.rows(f, DEV) for f in members]
        sc = mean_scores(rows_list, members, DEV)
        sc_k = {sid: v for sid, v in sc.items()
                if _note(rows_list[0][sid], sid) in held[k] and _note(rows_list[0][sid], sid) not in spec.exclude_dev}
        t_fold[k] = choose_threshold(sc_k, refs[DEV])
        dev.update(sc_k)
        fold_of.update({sid: k for sid in sc_k})
    b.scores[DEV] = dev
    t_test = float(np.mean([t_fold[k] for k in sorted(t_fold)]))
    b.thresholds.update({"real_dev": None, "real_dev_by_fold": t_fold, "real_test_applied": t_test if TEST in splits else None})
    b.preds[MAIN_OP] = {DEV: {sid: int(v >= t_fold[fold_of[sid]]) for sid, v in dev.items()}}
    if TEST in splits:
        b.scores[TEST] = mean_scores([store.rows(f, TEST) for f in spec.folders], spec.folders, TEST)
        b.preds[MAIN_OP][TEST] = {sid: int(v >= t_test) for sid, v in b.scores[TEST].items()}


def _synthetic_threshold(b: Built, store: PredStore, syn: SynLabels) -> None:
    """Max-F2 threshold of the same scores on synthetic dev (no real data at all); the operating point is reported next to
    the real-dev one. Missing synthetic predictions leave the system available, without this operating point."""
    b.thresholds.update({"synthetic_dev": None, "synthetic_dev_config": None, "synthetic_dev_note": None})
    labels = syn.get(b.spec.synthetic)
    if labels is None:
        b.thresholds["synthetic_dev_note"] = f"synthetic statement file {b.spec.synthetic} not found"
        return
    srcs = [store.synthetic_source(f) for f in b.spec.folders]
    if None in srcs:
        b.thresholds["synthetic_dev_note"] = f"no synthetic dev predictions for {b.spec.folders[srcs.index(None)]}"
        return
    try:
        sc = mean_scores([store.rows(s, SYN_DEV) for s in srcs], srcs, SYN_DEV)
    except Unavailable as e:
        b.thresholds["synthetic_dev_note"] = str(e)
        return
    ids = sorted(s for s in labels if s in sc)
    if not ids or not any(labels[s] for s in ids):
        b.thresholds["synthetic_dev_note"] = "its synthetic dev predictions do not match the synthetic dev statements"
        return
    if len(ids) < len(labels):
        b.thresholds["synthetic_dev_note"] = f"{len(labels) - len(ids)} synthetic dev statements have no score"
    t = float(best_f2_threshold(np.array([sc[s] for s in ids]), np.array([labels[s] for s in ids])))
    b.thresholds["synthetic_dev"] = t
    if b.spec.kind == "scored":
        cfg_t = store.config(srcs[0]).get("threshold_synthetic_dev")
        b.thresholds["synthetic_dev_config"] = cfg_t
        if cfg_t is not None and not math.isclose(cfg_t, t, rel_tol=1e-9, abs_tol=1e-12):
            b.checks.append(f"synthetic-dev threshold {t} differs from config.json's {cfg_t}")
    b.preds[SYN_OP] = {sp: {sid: int(v >= t) for sid, v in sc_sp.items()} for sp, sc_sp in b.scores.items()}


def coverage_problems(b: Built, refs: dict) -> list[str]:
    out = []
    for sp, ref in refs.items():
        have = b.scores.get(sp) if b.spec.scored else b.answers.get(sp)
        need = [sid for sid, g in ref.items() if not (sp == DEV and g["note_id"] in b.spec.exclude_dev)]
        missing = [sid for sid in need if sid not in (have or {})]
        if missing:
            out.append(f"{sp}: {len(missing)} of {len(need)} reference statements have no prediction, e.g. {missing[:3]}")
    return out


def resolve_exclusion(spec: Spec, store: PredStore) -> tuple[Spec, str | None]:
    """The real_dev notes left out of a system's evaluation: `exclude_notes_dev` from the configuration or, by default, the
    notes its runs recorded as excluded on purpose (config.json "excluded_note_ids": {"real_dev": [...]}, e.g. the worked
    examples of the real-dev-shot Llama, which it does not predict)."""
    recorded = sorted({n for f in spec.folders for n in ((store.config(f).get("excluded_note_ids") or {}).get(DEV) or [])})
    if spec.exclude_dev is None:
        return replace(spec, exclude_dev=frozenset(recorded),
                       exclude_source="config.json excluded_note_ids" if recorded else None), None
    note = None
    if recorded and set(recorded) != set(spec.exclude_dev):
        note = (f"exclude_notes_dev {sorted(spec.exclude_dev)} (configuration, used) differs from the excluded_note_ids "
                f"{recorded} recorded in config.json")
    return replace(spec, exclude_source="configuration (exclude_notes_dev)" if spec.exclude_dev else None), note


def build_system(spec: Spec, store: PredStore, refs: dict, splits, syn: SynLabels | None, root: Path,
                 files: dict | None = None) -> Built:
    """Scores, thresholds and predictions of one system on `splits`, with thresholds chosen on refs[real_dev]."""
    if spec.kind == "best_of":
        return Built(spec, reason="a best_of system is one of its candidates, chosen by resolve_best_of")
    spec, note = resolve_exclusion(spec, store)
    b = Built(spec)
    if note:
        b.checks.append(note)
    strange = sorted(spec.exclude_dev - {g["note_id"] for g in refs[DEV].values()})
    if strange:
        b.checks.append(f"excluded notes that are not real_dev reference notes: {strange}")
    if not spec.configured:
        b.reason = "not configured yet (TODO in the configuration)"
        return b
    missing = [f for f in spec.folders if not store.folder(f).is_dir()]
    if missing:
        b.reason = f"prediction folder(s) not found: {missing}"
        return b
    try:
        if spec.kind == "pred_only":
            _build_pred_only(b, store, splits)
        elif spec.kind == "crossfit":
            _build_crossfit(b, store, refs, splits, root, files if files is not None else {})
        else:
            _build_scored(b, store, refs, splits)
        problems = coverage_problems(b, {sp: refs[sp] for sp in splits})
        if problems:
            raise Unavailable("; ".join(problems))
        if spec.scored and syn is not None:
            _synthetic_threshold(b, store, syn)
    except Unavailable as e:
        b.reason = str(e)
        return b
    b.available = True
    return b


# ----------------------------------------------------------------------------------------------------------------- metrics
def fbeta(tp: int, fp: int, fn: int, beta: float) -> float:
    b2 = beta * beta
    den = (1 + b2) * tp + b2 * fn + fp
    return (1 + b2) * tp / den if tp else 0.0


def split_metrics(ref: dict, preds: dict, scores: dict | None, n_boot: int = N_BOOT, seed: int = SEED) -> dict:
    """Every registered metric of one system on one split's reference statements (rows sorted by note and statement id,
    so the note-level bootstrap is deterministic)."""
    ids = sorted(ref, key=lambda s: (ref[s]["note_id"], s))
    missing = [s for s in ids if s not in preds]
    if missing:
        raise Unavailable(f"{len(missing)} reference statements without a prediction")
    rows = []
    for s in ids:
        g = ref[s]
        r = {"note_id": g["note_id"], "gold": g["binary"], "pred": int(preds[s]), "type": g["type"]}
        if scores is not None:
            r["score"] = scores[s]
        rows.append(r)
    m = M.compute(rows, n_boot=n_boot, seed=seed)
    m.setdefault("pr_auc", None)
    m["f3"] = fbeta(m["tp"], m["fp"], m["fn"], 3)
    by_note = collections.defaultdict(list)
    for r in rows:
        by_note[r["note_id"]].append(r)
    crit_notes = [n for n, rs in by_note.items() if any(x["gold"] for x in rs)]
    m["n_notes_with_critical"] = len(crit_notes)
    m["n_notes_complete"] = sum(all(x["pred"] for x in by_note[n] if x["gold"]) for n in crit_notes)
    sub = collections.defaultdict(lambda: [0, 0])
    for s in ids:
        if ref[s]["binary"]:
            k = ref[s]["subtype"] or "UNSPECIFIED"
            sub[k][0] += 1
            sub[k][1] += int(preds[s])
    m["recall_by_subtype"] = {k: {"n": sub[k][0], "tp": sub[k][1], "recall": sub[k][1] / sub[k][0] if sub[k][0] else None,
                                  "ci95": M.wilson(sub[k][1], sub[k][0])}
                              for k in [*SUBTYPES, *sorted(set(sub) - set(SUBTYPES))]}
    conf = {t: {"pred_critical": 0, "pred_not_critical": 0} for t in TYPES}
    for s in ids:
        conf.setdefault(ref[s]["type"], {"pred_critical": 0, "pred_not_critical": 0})
        conf[ref[s]["type"]]["pred_critical" if preds[s] else "pred_not_critical"] += 1
    m["confusion"] = conf
    m["bootstrap"] = {"unit": "note", "n": n_boot, "seed": seed}
    return m


def eval_ref(ref: dict, b: Built, split: str) -> dict:
    """The reference statements a system is evaluated on (its excluded real_dev notes left out)."""
    if split == DEV and b.spec.exclude_dev:
        return {s: g for s, g in ref.items() if g["note_id"] not in b.spec.exclude_dev}
    return ref


def system_report(b: Built, refs: dict, splits, n_boot: int, seed: int) -> dict:
    s = b.spec
    out = {"label": s.label, "kind": s.kind, "prediction_dirs": [f"results/predictions/{f}" for f in s.folders],
           "available": b.available, "reason": b.reason, "excluded_dev_notes": sorted(s.exclude_dev or ()),
           "excluded_dev_notes_source": s.exclude_source,
           "thresholds": b.thresholds or None, "checks": b.checks, "metrics": {}}
    if s.kind == "crossfit":
        out["folds"] = {k: list(v) for k, v in s.folds.items()}
        out["fold_notes_are"] = s.fold_notes_are
    if not b.available:
        return out
    for sp in splits:
        ref = eval_ref(refs[sp], b, sp)
        ops = {}
        if s.scored:
            for op in (MAIN_OP, SYN_OP):
                p = b.op_preds(op, sp)
                if p is not None:
                    ops[op] = split_metrics(ref, p, b.split_scores(sp), n_boot, seed)
        else:
            ops[ANSWERS] = split_metrics(ref, b.answers[sp], None, n_boot, seed)
        first = next(iter(ops.values()))
        out["metrics"][sp] = {"in_sample_threshold": sp == DEV and s.scored, "n_notes": first["n_notes"],
                              "n_statements": first["n_statements"], "n_critical": first["n_critical"],
                              "pr_auc": first["pr_auc"], "operating_points": ops}
    return out


# ------------------------------------------------------------------------------------------------------------- comparisons
def decide(ci) -> str:
    if ci[0] > 0:
        return "a_better"
    if ci[1] < 0:
        return "b_better"
    return "no_significant_difference"


def decision_text(decision: str, level: float, a: str, b: str, metric: str = METRIC) -> str:
    lvl, what = f"{100 * level:.2f}%", metric.upper() if metric.startswith("f") else metric
    if decision == "a_better":
        return f"{a} better: the {lvl} interval of the {what} difference lies above 0"
    if decision == "b_better":
        return f"{b} better: the {lvl} interval of the {what} difference lies below 0"
    return (f"no significant difference detected: the {lvl} interval of the {what} difference includes 0 (not evidence of "
            "equivalence)")


def compare_pair(A: Built, B: Built, ref: dict, split: str, op: str = MAIN_OP, n_boot: int = N_BOOT, seed: int = SEED,
                 primary: bool = False, subset=None) -> dict | None:
    """Note-level paired bootstrap of A - B (compare.paired) on the reference statements both systems predict."""
    a, b = A.op_preds(op, split), B.op_preds(op, split)
    if a is None or b is None:
        return None
    gold = ref if subset is None else {s: ref[s] for s in subset if s in ref}
    r = paired(gold, a, b, n_boot=n_boot, seed=seed, n_primary=N_PRIMARY if primary else None, family_alpha=FAMILY_ALPHA)
    if r is None:
        return None
    out = {"n_notes": r["n_notes"], "n_statements": r["n_statements"], "n_critical": r["n_critical"],
           "a": {k: float(v) for k, v in r["a"].items()}, "b": {k: float(v) for k, v in r["b"].items()}, "delta": {}}
    for m in ("recall", "precision", "f1", "f2"):
        d = r[f"delta_{m}"]
        out["delta"][m] = {"value": float(d["value"]), "ci95": d["ci95"], "p_a_not_better": d["p_a_not_better"]}
        if primary:
            out["delta"][m]["ci_primary"] = d["ci_primary"]
    return out


def compare_pr_auc(A: Built, B: Built, ref: dict, split: str, n_boot: int, seed: int, subset=None) -> dict | None:
    sa, sb = A.split_scores(split), B.split_scores(split)
    if not sa or not sb:
        return None
    gold = ref if subset is None else {s: ref[s] for s in subset if s in ref}
    return paired_pr_auc(gold, sa, sb, n_boot=n_boot, seed=seed)


def pr_auc_of(b: Built, ref: dict, split: str = DEV) -> float | None:
    sc = b.split_scores(split)
    if not sc:
        return None
    ref = eval_ref(ref, b, split)
    ids = sorted(s for s in ref if s in sc)
    y = [ref[s]["binary"] for s in ids]
    if not ids or sum(y) in (0, len(y)):
        return None
    return float(average_precision_score(y, [sc[s] for s in ids]))


def choose_ablation_model(p3: dict, systems: dict, ref_dev: dict, label_set: str) -> dict:
    """Registered rule (amendment 1, primary 3): the trained model whose with-look-alikes arm ensemble has the higher real_dev
    PR-AUC (reference labels; out-of-fold when cross-fitted); tie: LoRA. PR-AUCs are compared at 12 decimals."""
    tie = p3.get("tie", "lora")
    cands = {}
    for model, arms in p3["look_alikes"].items():
        A, B = systems.get(arms["with"]), systems.get(arms["without"])
        row = {"with": arms["with"], "without": arms["without"], "pr_auc_real_dev": None,
               "cross_fitted": bool(A and A.spec.kind == "crossfit"), "without_available": bool(B and B.available),
               "reason": None}
        if A is None or not A.available:
            row["reason"] = f"with-look-alikes arm unavailable: {A.reason if A else 'not defined'}"
        elif not A.spec.scored:
            row["reason"] = "with-look-alikes arm has no scores"
        else:
            row["pr_auc_real_dev"] = pr_auc_of(A, ref_dev)
        cands[model] = row
    elig = {m: round(r["pr_auc_real_dev"], 12) for m, r in cands.items() if r["pr_auc_real_dev"] is not None}
    chosen, tied = None, []
    if elig:
        best = max(elig.values())
        tied = sorted(m for m, v in elig.items() if v == best)
        chosen = tie if tie in tied else tied[0]
    return {"rule": "the trained model whose with-look-alikes arm ensemble has the higher real_dev PR-AUC (reference labels; "
                    "out-of-fold when cross-fitted); tie: " + tie,
            "labels": label_set, "candidates": cands, "chosen": chosen, "tie_break": tie, "tied": len(tied) > 1,
            "record": None}


def resolve_best_of(spec: Spec, systems: dict, ref_dev: dict, label_set: str) -> tuple[Built, dict]:
    """Amendment 2 ('tuning'): the final variant of a trained model is the candidate seed ensemble with the highest real_dev
    PR-AUC (reference labels); ties go to the earlier candidate (listed simplest first: v1, then simpler). PR-AUCs are
    compared at 12 decimals. Returns the chosen candidate under this system's name, and the record of the choice."""
    cands = {}
    for c in spec.candidates:
        b = systems.get(c)
        row = {"pr_auc_real_dev": None, "reason": None}
        if b is None or not b.available:
            row["reason"] = f"unavailable: {b.reason if b else 'not defined'}"
        elif not b.spec.scored:
            row["reason"] = "no scores"
        else:
            row["pr_auc_real_dev"] = pr_auc_of(b, ref_dev)
        cands[c] = row
    elig = [(c, round(r["pr_auc_real_dev"], 12)) for c, r in cands.items() if r["pr_auc_real_dev"] is not None]
    chosen = None
    if elig:
        best = max(v for _, v in elig)
        chosen = next(c for c, v in elig if v == best)
    rec = {"rule": "highest real_dev PR-AUC of the seed ensemble (reference labels); ties: the earlier candidate (v1, then "
                   "simpler)", "labels": label_set, "candidates": cands, "chosen": chosen, "record": None}
    if chosen is None:
        return Built(spec, reason="no candidate variant is available"), rec
    b = systems[chosen]
    return replace(b, spec=replace(b.spec, name=spec.name, label=f"{spec.label} (= {chosen})")), rec


def primary_pairs(cfg_primary: list, choice: dict | None) -> list[tuple[dict, str | None, str | None, str | None]]:
    """(primary entry, A, B, reason if unavailable) with primary 3's arms taken from the model choice."""
    out = []
    for p in cfg_primary:
        if "look_alikes" in p:
            chosen = (choice or {}).get("chosen")
            if not chosen:
                out.append((p, None, None, "no with-look-alikes arm is available: the primary-3 model cannot be chosen"))
                continue
            arms = p["look_alikes"][chosen]
            out.append((p, arms["with"], arms["without"], None))
        else:
            out.append((p, p["a"], p["b"], None))
    return out


def run_primaries(cfg_primary: list, systems: dict, ref: dict, split: str, choice: dict | None, n_boot: int, seed: int,
                  in_sample: bool, subset=None, next_to: bool = True, decision_metric: str = METRIC) -> list[dict]:
    """The primary comparisons at the primary level (98.33%, 95% also kept); decided on `decision_metric` (F2 as registered;
    recall only for the positive-only D25 subsets, where precision and F2 carry no information)."""
    out = []
    for p, a, b, why in primary_pairs(cfg_primary, choice):
        A, B = systems.get(a), systems.get(b)
        rec = {"id": p.get("id"), "question": p.get("question"), "a": a, "b": b,
               "a_label": A.spec.label if A else None, "b_label": B.spec.label if B else None, "split": split,
               "in_sample": in_sample, "metric": decision_metric, "level": PRIMARY_LEVEL, "operating_point": MAIN_OP,
               "available": False, "reason": why, "result": None, "decision": None, "decision_text": None}
        if why is None:
            bad = [f"{n}: {s.reason if s else 'not defined'}" for n, s in ((a, A), (b, B)) if not (s and s.available)]
            if bad:
                rec["reason"] = "; ".join(bad)
            else:
                r = compare_pair(A, B, ref, split, MAIN_OP, n_boot, seed, primary=True, subset=subset)
                if r is None:
                    rec["reason"] = "no common statements"
                else:
                    rec.update(available=True, result=r, decision=decide(r["delta"][decision_metric]["ci_primary"]))
                    rec["decision_text"] = decision_text(rec["decision"], PRIMARY_LEVEL, a, b, decision_metric)
                    if next_to:
                        syn = None
                        if A.spec.scored or B.spec.scored:
                            syn = compare_pair(A, B, ref, split, SYN_OP, n_boot, seed, subset=subset)
                        rec["reported_next_to_it"] = {"synthetic_dev_threshold": syn,
                                                      "pr_auc": compare_pr_auc(A, B, ref, split, n_boot, seed, subset)}
        if next_to:
            rec.setdefault("reported_next_to_it", {"synthetic_dev_threshold": None, "pr_auc": None})
        out.append(rec)
    return out


def secondary_pairs(sec: dict) -> list[tuple[str, str, str | None]]:
    pairs, comp = [], sec.get("comparator")
    for v, v1 in (sec.get("variants") or {}).items():
        pairs.append((v, v1, f"{v} vs its v1 version"))
        if comp:
            pairs.append((v, comp, f"{v} vs {comp}"))
    for pr in sec.get("pairs") or []:
        a, b = pr if isinstance(pr, (list, tuple)) else str(pr).split(":")
        pairs.append((a, b, None))
    seen, out = set(), []
    for a, b, q in pairs:
        if (a, b) not in seen:
            seen.add((a, b))
            out.append((a, b, q))
    return out


def run_secondary(sec: dict, systems: dict, ref: dict, split: str, n_boot: int, seed: int, in_sample: bool) -> list[dict]:
    out = []
    for a, b, q in secondary_pairs(sec):
        A, B = systems.get(a), systems.get(b)
        rec = {"a": a, "b": b, "a_label": A.spec.label if A else None, "b_label": B.spec.label if B else None,
               "question": q, "split": split, "in_sample": in_sample, "level": SECONDARY_LEVEL, "available": False,
               "reason": None, "result": None, "direction": None, "pr_auc": None}
        bad = [f"{n}: {s.reason if s else 'not defined'}" for n, s in ((a, A), (b, B)) if not (s and s.available)]
        if bad:
            rec["reason"] = "; ".join(bad)
        elif (A.spec.kind, A.spec.folders, A.spec.folds) == (B.spec.kind, B.spec.folders, B.spec.folds):
            rec["reason"] = "the same system on both sides (e.g. the v1 version was chosen as the final variant)"
        else:
            r = compare_pair(A, B, ref, split, MAIN_OP, n_boot, seed)
            if r is None:
                rec["reason"] = "no common statements"
            else:
                rec.update(available=True, result=r, direction=decide(r["delta"][METRIC]["ci95"]),
                           pr_auc=compare_pr_auc(A, B, ref, split, n_boot, seed))
        out.append(rec)
    return out


# ------------------------------------------------------------------------------------------------------------- sensitivity
def primary_system_names(cfg_primary: list, choice: dict | None) -> list[str]:
    return list(dict.fromkeys(n for _, a, b, _ in primary_pairs(cfg_primary, choice) for n in (a, b) if n))


def d25_subsets(ref: dict, prov: dict) -> dict[str, set]:
    """The registered D25 subsets of the evaluation statements: membership from the silver provenance (annotators A / B,
    adjudication rule, screening, silver `uncertain`), positives from the reference labels."""
    pos = {s for s, g in ref.items() if g["binary"]}
    both = {s for s in pos if prov.get(s, {}).get("a") == 1 and prov.get(s, {}).get("b") == 1}
    return {"without_a1_decided": {s for s in ref if prov.get(s, {}).get("rule") != "A1"},
            "both_annotators_critical": both,
            "adjudication_decided_positives": pos - both,
            "screened_yes_notes": {s for s in ref if prov.get(s, {}).get("screen") == "yes"},
            "without_uncertain": {s for s in ref if not prov.get(s, {}).get("uncertain")}}


def _subset_size(ref: dict, subset) -> dict:
    sel = [ref[s] for s in subset if s in ref]
    return {"n_statements": len(sel), "n_critical": sum(g["binary"] for g in sel), "n_notes": len({g["note_id"] for g in sel})}


def run_sensitivity(ctx: dict) -> dict:
    """(a)/(b) the primaries rerun with other label sets, (c) unanimous first-round panel votes, (d) the D25 subsets."""
    cfg, specs, systems, refs = ctx["cfg"], ctx["specs"], ctx["systems"], ctx["refs"]
    split, choice, n_boot, seed = ctx["eval_split"], ctx["choice"], ctx["n_boot"], ctx["seed"]
    sens, prim = cfg.get("sensitivity") or {}, cfg["primary"]
    in_sample = split == DEV
    names = primary_system_names(prim, choice)
    out = {"label_sets": {}, "unanimous_r0": None, "d25_subsets": None}
    for name, sets in (sens.get("label_sets") or {}).items():
        dev_set, test_set = sets.get("dev"), sets.get("test")
        rec = {"available": False, "reason": None, "dev_labels": dev_set, "eval_labels": dev_set if in_sample else test_set}
        try:
            alt_refs, info = load_reference(dev_set, [DEV], ctx["root"], ctx["meta"])
            ctx["label_info"][f"sensitivity:{name}:dev"] = info
            if not in_sample:
                alt_test, info_t = load_reference(test_set, [TEST], ctx["root"], ctx["meta"])
                alt_refs[TEST] = alt_test[TEST]
                ctx["label_info"][f"sensitivity:{name}:test"] = info_t
        except LabelError as e:
            rec["reason"] = str(e)
            out["label_sets"][name] = rec
            continue
        alt_systems = {n: build_system(specs[n], ctx["store"], alt_refs, ctx["splits"], None, ctx["root"], ctx["fold_files"])
                       for n in names}
        rec.update(available=True,
                   thresholds={n: s.thresholds or {"unavailable": s.reason} for n, s in alt_systems.items()},
                   thresholds_rechosen=run_primaries(prim, alt_systems, alt_refs[split], split, choice, n_boot, seed,
                                                     in_sample, next_to=False),
                   thresholds_fixed=run_primaries(prim, systems, alt_refs[split], split, choice, n_boot, seed, in_sample,
                                                  next_to=False))
        out["label_sets"][name] = rec
    ref = refs[split]
    if sens.get("unanimous_r0"):
        rec = {"available": False, "reason": None}
        if not any(g.get("unanimous_r0") is not None for g in ref.values()):
            rec["reason"] = f"the reference label set ({ctx['label_sets'][split]}) has no unanimous_r0 field"
        else:
            sub = {s for s, g in ref.items() if g.get("unanimous_r0") is True}
            rec.update(available=True, **_subset_size(ref, sub),
                       primaries=run_primaries(prim, systems, ref, split, choice, n_boot, seed, in_sample, subset=sub,
                                               next_to=False))
        out["unanimous_r0"] = rec
    wanted = sens.get("d25_subsets") or []
    if wanted:
        prov = ctx["provenance"]
        rec = {"available": prov is not None, "reason": None if prov is not None else ctx.get("provenance_reason"),
               "subsets": {}}
        if prov is not None:
            subs = d25_subsets(ref, prov)
            for name in wanted:
                rec["subsets"][name] = {"definition": D25[name], "metric": "recall" if name in POSITIVE_ONLY else METRIC,
                                        **_subset_size(ref, subs[name]),
                                        "primaries": run_primaries(prim, systems, ref, split, choice, n_boot, seed,
                                                                   in_sample, subset=subs[name], next_to=False,
                                                                   decision_metric="recall" if name in POSITIVE_ONLY else METRIC)}
        out["d25_subsets"] = rec
    return out


# --------------------------------------------------------------------------------------------------------- label agreement
def kappa(x: list, y: list) -> float | None:
    n = len(x)
    if not n:
        return None
    cats = sorted(set(x) | set(y))
    po = sum(a == b for a, b in zip(x, y)) / n
    cx, cy = collections.Counter(x), collections.Counter(y)
    pe = sum(cx[c] * cy[c] for c in cats) / (n * n)
    return None if pe == 1 else (po - pe) / (1 - pe)


def label_agreement(ref: dict, silver: dict) -> dict:
    """Agreement of the reference labels with silver on the same statements (six-way and CRITICAL vs not)."""
    ids = sorted(s for s in ref if s in silver)
    r6, s6 = [ref[s]["type"] for s in ids], [silver[s]["type"] for s in ids]
    rb, sb = [ref[s]["binary"] for s in ids], [silver[s]["binary"] for s in ids]
    conf = {t: {u: 0 for u in TYPES} for t in TYPES}
    for a, b in zip(r6, s6):
        conf.setdefault(a, {u: 0 for u in TYPES})[b] = conf.get(a, {}).get(b, 0) + 1
    return {"n": len(ids), "binary_agreement": (sum(a == b for a, b in zip(rb, sb)) / len(ids)) if ids else None,
            "kappa_binary": kappa(rb, sb), "six_way_agreement": (sum(a == b for a, b in zip(r6, s6)) / len(ids)) if ids else None,
            "kappa_six_way": kappa(r6, s6), "n_critical_reference": sum(rb), "n_critical_silver": sum(sb), "confusion": conf}


# ------------------------------------------------------------------------------------------------------------------- run
def verify_frozen(folders: list[str], root: Path) -> dict:
    """Every prediction folder the final analysis reads is in the systems-freeze manifest, and its real_dev / real_test files
    are unchanged since the freeze."""
    p = test_lock._find(root, test_lock.FREEZE_MANIFEST)
    fz = json.loads(p.read_text(encoding="utf-8"))
    by_dir = {s.get("prediction_dir"): s for s in fz.get("systems", [])}
    problems = []
    for f in folders:
        key = f"results/predictions/{f}"
        s = by_dir.get(key)
        if s is None:
            problems.append(f"{f}: not in the systems-freeze manifest")
            continue
        recorded = s.get("prediction_files", {})
        for sp in (DEV, TEST):
            rel = f"{key}/{sp}.jsonl"
            if (root / rel).exists():
                if rel not in recorded:
                    problems.append(f"{rel}: not recorded in the freeze manifest")
                elif test_lock.sha256_file(root / rel) != recorded[rel]:
                    problems.append(f"{rel}: changed after the freeze")
    if problems:
        more = f" (+{len(problems) - 8} more)" if len(problems) > 8 else ""
        raise SystemExit("final analysis: every prediction folder it reads must be frozen and unchanged: "
                         + "; ".join(problems[:8]) + more)
    return {"path": _rel(p, root), "sha256": test_lock.sha256_file(p), "created_at": fz.get("created_at"),
            "n_folders_checked": len(folders)}


def _provenance(root: Path):
    if root.resolve() != ROOT.resolve():
        return None, "the silver provenance is rebuilt only for the project root (pass `provenance` otherwise)"
    from consulttrace.eval.sensitivity import build_provenance
    try:
        return build_provenance(), None
    except (OSError, KeyError, ValueError) as e:
        return None, f"silver provenance unavailable: {e}"


def run(mode: str = "final", root=None, config=None, n_boot: int = N_BOOT, seed: int = SEED, dev_labels: str | None = None,
        provenance=None) -> dict:
    """The whole analysis; returns the final_analysis.json document (written by write_outputs)."""
    if mode not in ("final", "dev_dry_run"):
        raise ValueError(mode)
    root = Path(root or ROOT)
    cfg_path = _abs(config or CONFIG, root)
    cfg, specs = load_config(cfg_path)
    final = mode == "final"
    if final and ((dev_labels and dev_labels != cfg["labels"]["dev"]) or n_boot != N_BOOT or seed != SEED):
        raise SystemExit("the final mode uses the registered settings: labels.dev, 2,000 resamples, seed 0")
    splits, eval_split = ([DEV, TEST], TEST) if final else ([DEV], DEV)
    dev_set, test_set = dev_labels or cfg["labels"]["dev"], cfg["labels"]["test"]
    warnings: list[str] = []
    store = PredStore(root, {DEV, SYN_DEV} | ({TEST} if final else set()))
    lock_note = freeze = None
    if final:  # before any real_test file or label is opened
        folders = sorted({f for s in specs.values() if s.configured for f in s.folders if store.folder(f).is_dir()})
        sens_sets = sorted((cfg.get("sensitivity") or {}).get("label_sets") or {})
        lock_note = test_lock.require(folders, test_set, tool="final_analysis", root=root,
                                      purpose=f"registered final analysis on {test_set} labels, with its registered "
                                              f"sensitivity analyses (label sets: {', '.join(sens_sets) or 'none'}; "
                                              "unanimous first-round votes; D25 subsets) in the same run")
        freeze = verify_frozen(folders, root)
    meta = statement_meta(root)
    label_info: dict = {}
    try:
        refs_dev, label_info["dev"] = load_reference(dev_set, [DEV], root, meta)
        refs = {DEV: refs_dev[DEV]}
        if final:
            refs_test, label_info["test"] = load_reference(test_set, [TEST], root, meta)
            refs[TEST] = refs_test[TEST]
    except LabelError as e:
        raise SystemExit(f"reference labels: {e}") from None
    n_dev_notes = len({m["note_id"] for m in meta.values() if m["split"] == DEV})
    if label_info["dev"]["splits"][DEV]["n_notes"] < n_dev_notes:
        warnings.append(f"the dev reference labels ({dev_set}) cover {label_info['dev']['splits'][DEV]['n_notes']} of the "
                        f"{n_dev_notes} real_dev notes")
    consistency = None
    if final:
        full_dev, _ = load_reference(test_set, [DEV], root, meta)
        both = sorted(set(refs[DEV]) & set(full_dev[DEV]))
        differ = [s for s in both if full_dev[DEV][s]["type"] != refs[DEV][s]["type"]]
        consistency = {"dev_labels": dev_set, "test_labels": test_set, "n": len(both), "n_differ": len(differ),
                       "examples": differ[:10]}
        if differ:
            warnings.append(f"{len(differ)} real_dev labels differ between {dev_set} (thresholds) and the real_dev rows of "
                            f"{test_set}")
    syn, fold_files = SynLabels(root), {}
    systems = {n: build_system(s, store, refs, splits, syn, root, fold_files) for n, s in specs.items() if s.kind != "best_of"}
    variant_choice = {}
    for n, s in specs.items():
        if s.kind == "best_of":
            systems[n], variant_choice[n] = resolve_best_of(s, systems, refs[DEV], dev_set)
    _check_record(root, VARIANT_RECORD, {n: v["chosen"] for n, v in variant_choice.items()}, variant_choice, final, warnings)
    warnings += [f"system {n} unavailable: {b.reason}" for n, b in systems.items() if not b.available]
    must = [n for p in cfg["primary"] if "look_alikes" not in p for n in (p["a"], p["b"])]
    bad = [f"{n}: {systems[n].reason}" for n in must if not systems[n].available]
    if final and bad:
        raise SystemExit("final analysis: a system of primary 1 or 2 is unavailable: " + "; ".join(bad))
    p3 = next((p for p in cfg["primary"] if "look_alikes" in p), None)
    choice = choose_ablation_model(p3, systems, refs[DEV], dev_set) if p3 else None
    if choice is not None:
        _check_record(root, CHOICE_RECORD, {"primary_3": choice["chosen"]}, {"primary_3": choice}, final, warnings)
        if choice["chosen"] is None:
            warnings.append("primary 3 not available: no with-look-alikes arm can be scored")
    prov_reason = None
    if provenance is None and ((cfg.get("sensitivity") or {}).get("d25_subsets")):
        provenance, prov_reason = _provenance(root)
    try:
        silver, label_info["silver"] = load_reference("silver", splits, root, meta)
        agreement = {sp: label_agreement(refs[sp], silver[sp]) for sp in splits}
    except LabelError as e:
        agreement = {"unavailable": str(e)}
    in_sample = not final
    reports = {n: system_report(b, refs, splits, n_boot, seed) for n, b in systems.items()}
    primaries = run_primaries(cfg["primary"], systems, refs[eval_split], eval_split, choice, n_boot, seed, in_sample)
    secondary = run_secondary(cfg.get("secondary") or {}, systems, refs[eval_split], eval_split, n_boot, seed, in_sample)
    ctx = {"cfg": cfg, "specs": specs, "systems": systems, "refs": refs, "eval_split": eval_split, "splits": splits,
           "choice": choice, "n_boot": n_boot, "seed": seed, "root": root, "meta": meta, "store": store,
           "fold_files": fold_files, "label_info": label_info, "provenance": provenance, "provenance_reason": prov_reason,
           "label_sets": {DEV: dev_set, TEST: test_set}}
    sensitivity = run_sensitivity(ctx)
    notes = []
    if final:
        notes += ["The registered final analysis: thresholds and the primary-3 model choice on the real_dev reference labels "
                  f"({dev_set}), every comparison on the 60 real_test notes with the {test_set} labels (5-judge AI panel).",
                  "real_dev metrics of thresholded systems are in-sample (their thresholds were chosen on those notes).",
                  "This is the second, disclosed use of the 60 real_test notes (final_analysis_amendment_1.test_set)."]
    else:
        notes += ["DEV DRY RUN, NOT THE FINAL ANALYSIS: thresholds, the primary-3 model choice and every metric and comparison "
                  f"use the same 20 real_dev notes ({dev_set} labels): in-sample, optimistic for every thresholded system. "
                  "No real_test file or label was read."]
    notes.append("Primary decisions use the 98.33% (Bonferroni, 3 primaries) note-level paired bootstrap interval of the F2 "
                 "difference; an interval that includes 0 means no significant difference was detected, not equivalence. "
                 "Everything else is exploratory (95%).")
    out = {"schema_version": SCHEMA_VERSION,
           "what": "ConsultTrace final analysis" if final else "ConsultTrace final analysis — DEV DRY RUN (in-sample, real_dev only)",
           "mode": mode, "created": test_lock.now_ist(),
           "registered": "configs/primary_comparisons.yaml: final_analysis + final_analysis_amendment_1 (reference labels: "
                         "5-judge AI panel)",
           "evaluation_split": eval_split, "in_sample": in_sample, "notes": notes,
           "settings": {"metric": METRIC, "beta": 2, "n_boot": n_boot, "seed": seed, "bootstrap_unit": "note",
                        "family_alpha": FAMILY_ALPHA, "n_primary": N_PRIMARY, "primary_level": PRIMARY_LEVEL,
                        "secondary_level": SECONDARY_LEVEL,
                        "threshold_rule": "max F2 on the system's real_dev statements (run_classic.best_f2_threshold)",
                        "ensemble_rule": "per-statement mean of the members' scores; one threshold for the ensemble",
                        "crossfit_rule": "real_dev: out-of-fold mean score, threshold of the statement's own fold (max F2 on "
                                         "that fold's held-out notes); real_test: mean over all fold members, threshold = "
                                         "mean of the fold thresholds"},
           "inputs": {"config": {"path": _rel(cfg_path, root), "sha256": test_lock.sha256_file(cfg_path)},
                      "git_head": _git_head(root), "labels": label_info, "prediction_files": dict(sorted(store.files.items())),
                      "synthetic_files": syn.files, "fold_files": fold_files, "freeze_manifest": freeze, "test_lock": lock_note},
           "systems": reports, "primary_3_model_choice": choice, "variant_choice": variant_choice,
           "primary": primaries, "secondary": secondary,
           "sensitivity": sensitivity, "label_agreement": agreement, "dev_label_consistency": consistency,
           "warnings": warnings}
    return _clean(out)


def _clean(x):
    """JSON-safe copy: numpy scalars to Python numbers; NaN / infinity are a bug, not a value."""
    if isinstance(x, dict):
        return {str(k): _clean(v) for k, v in x.items()}
    if isinstance(x, (list, tuple)):
        return [_clean(v) for v in x]
    if isinstance(x, (np.integer,)):
        return int(x)
    if isinstance(x, (float, np.floating)):
        v = float(x)
        if not math.isfinite(v):
            raise ValueError("non-finite number in the analysis output")
        return v
    if isinstance(x, np.bool_):
        return bool(x)
    return x


def _recorded(rec: dict) -> dict:
    """{key: chosen} of a choice record (primary-3 record: {"primary_3": chosen}; variant record: {"choices": {...}})."""
    return rec["choices"] if "choices" in rec else {"primary_3": rec.get("chosen")}


def _check_record(root: Path, path: Path, chosen: dict, targets: dict, final: bool, warnings: list) -> None:
    """Compare a choice made now with its record (written before the freeze); the final mode stops on a difference."""
    if not chosen:
        return
    rec_p = root / path
    if not rec_p.exists():
        if final:
            warnings.append(f"no recorded choice in {path}; the registered rule was applied now")
        return
    old = _recorded(json.loads(rec_p.read_text(encoding="utf-8")))
    for k, c in chosen.items():
        targets[k]["record"] = {"path": _rel(rec_p, root), "chosen": old.get(k), "matches": old.get(k) == c}
        if old.get(k) != c:
            msg = f"{k}: the rule now gives {c!r}, {path} records {old.get(k)!r}"
            if final:
                raise SystemExit(msg)
            warnings.append(msg)


def _write_record(root: Path, path: Path, chosen: dict, payload: dict) -> None:
    rec_p = root / path
    if rec_p.exists():
        old = _recorded(json.loads(rec_p.read_text(encoding="utf-8")))
        diff = {k: (old.get(k), c) for k, c in chosen.items() if old.get(k) != c}
        if diff:
            raise SystemExit(f"{path} records {({k: v[0] for k, v in diff.items()})}, the rule now gives "
                             f"{({k: v[1] for k, v in diff.items()})}: the choice is made once (investigate before changing it)")
        print(f"{path} already records this choice (kept)")
        return
    rec_p.parent.mkdir(parents=True, exist_ok=True)
    rec_p.write_text(json.dumps(payload, indent=1, ensure_ascii=False) + "\n", encoding="utf-8")
    print(f"wrote {path}")


def choose_variants_only(root=None, config=None, dev_labels: str | None = None, write: bool = True) -> dict:
    """--choose-variants: amendment 2's final variant per trained model (real_dev only); recorded once."""
    root = Path(root or ROOT)
    cfg_path = _abs(config or CONFIG, root)
    cfg, specs = load_config(cfg_path)
    dev_set = dev_labels or cfg["labels"]["dev"]
    try:
        refs_dev, info = load_reference(dev_set, [DEV], root)
    except LabelError as e:
        raise SystemExit(f"reference labels: {e}") from None
    store = PredStore(root, {DEV})
    best = {n: s for n, s in specs.items() if s.kind == "best_of"}
    if not best:
        raise SystemExit("no best_of system in the configuration")
    systems = {c: build_system(specs[c], store, {DEV: refs_dev[DEV]}, [DEV], None, root)
               for s in best.values() for c in s.candidates}
    out = {n: resolve_best_of(s, systems, refs_dev[DEV], dev_set)[1] for n, s in best.items()}
    for n, rec in out.items():
        print(f"{n}: " + ", ".join(f"{c} {r['pr_auc_real_dev']:.4f}" if r["pr_auc_real_dev"] is not None else f"{c} n/a"
                                   for c, r in rec["candidates"].items()) + f" -> {rec['chosen']}")
    chosen = {n: rec["chosen"] for n, rec in out.items()}
    if write and dev_set == cfg["labels"]["dev"] and all(chosen.values()):
        _write_record(root, VARIANT_RECORD, chosen,
                      {"what": "ConsultTrace final variant per trained model (amendment 2 'tuning', real_dev only)",
                       "created": test_lock.now_ist(), "choices": chosen, "details": _clean(out),
                       "label_file": {k: info[k] for k in ("set", "path", "sha256")},
                       "config": {"path": _rel(cfg_path, root), "sha256": test_lock.sha256_file(cfg_path)},
                       "prediction_files": dict(sorted(store.files.items()))})
    elif write:
        print("not recorded: " + ("a model has no available candidate" if not all(chosen.values()) else
                                  f"--dev-labels {dev_set} is not labels.dev"))
    return out


def choose_only(root=None, config=None, dev_labels: str | None = None, write: bool = True) -> dict:
    """--choose-ablation-model: the registered primary-3 model choice on real_dev only; recorded once."""
    root = Path(root or ROOT)
    cfg_path = _abs(config or CONFIG, root)
    cfg, specs = load_config(cfg_path)
    p3 = next((p for p in cfg["primary"] if "look_alikes" in p), None)
    if p3 is None:
        raise SystemExit("no look-alike primary in the configuration")
    dev_set = dev_labels or cfg["labels"]["dev"]
    try:
        refs_dev, info = load_reference(dev_set, [DEV], root)
    except LabelError as e:
        raise SystemExit(f"reference labels: {e}") from None
    store = PredStore(root, {DEV})
    names = {n for arms in p3["look_alikes"].values() for n in arms.values()}
    systems = {n: build_system(specs[n], store, {DEV: refs_dev[DEV]}, [DEV], None, root) for n in sorted(names)}
    choice = choose_ablation_model(p3, systems, refs_dev[DEV], dev_set)
    for model, r in choice["candidates"].items():
        pr = f"{r['pr_auc_real_dev']:.4f}" if r["pr_auc_real_dev"] is not None else "n/a"
        print(f"{model:8s} with-look-alikes arm {r['with']}: real_dev PR-AUC ({dev_set}) {pr}"
              + (f"  [{r['reason']}]" if r["reason"] else ""))
    print(f"chosen: {choice['chosen']}" + (" (tie -> " + choice["tie_break"] + ")" if choice["tied"] else ""))
    if write and choice["chosen"] and dev_set == cfg["labels"]["dev"]:
        _write_record(root, CHOICE_RECORD, {"primary_3": choice["chosen"]},
                      {"what": "ConsultTrace primary-3 model choice (registered rule, real_dev only)",
                       "created": test_lock.now_ist(), **_clean(choice),
                       "label_file": {k: info[k] for k in ("set", "path", "sha256")},
                       "config": {"path": _rel(cfg_path, root), "sha256": test_lock.sha256_file(cfg_path)},
                       "prediction_files": dict(sorted(store.files.items()))})
    return choice


# ----------------------------------------------------------------------------------------------------------------- outputs
def _lohi(ci) -> tuple:
    return (ci[0], ci[1]) if ci else (None, None)


def _cmp_row(rec: dict, primary: bool) -> dict:
    r = rec.get("result") or {}
    row = {"id": rec.get("id"), "a": rec["a"], "b": rec["b"], "split": rec["split"], "in_sample": rec["in_sample"],
           "level": rec["level"], "available": rec["available"], "n_notes": r.get("n_notes"),
           "n_statements": r.get("n_statements"), "n_critical": r.get("n_critical")}
    for m in ("f2", "recall", "precision", "f1"):
        row[f"a_{m}"], row[f"b_{m}"] = (r.get("a") or {}).get(m), (r.get("b") or {}).get(m)
    key = "ci_primary" if primary else "ci95"
    for m in ("f2", "recall", "precision", "f1"):
        d = (r.get("delta") or {}).get(m) or {}
        row[f"delta_{m}"] = d.get("value")
        row[f"delta_{m}_lo"], row[f"delta_{m}_hi"] = _lohi(d.get(key))
    if primary:
        row["decision"] = rec.get("decision")
        nxt = rec.get("reported_next_to_it") or {}
        sd = ((nxt.get("synthetic_dev_threshold") or {}).get("delta") or {}).get("f2") or {}
        row["synthetic_threshold_delta_f2"] = sd.get("value")
        row["synthetic_threshold_delta_f2_lo95"], row["synthetic_threshold_delta_f2_hi95"] = _lohi(sd.get("ci95"))
        pr = nxt.get("pr_auc") or {}
    else:
        row["direction_95"] = rec.get("direction")
        pr = rec.get("pr_auc") or {}
    dp = pr.get("delta_pr_auc") or {}
    row["a_pr_auc"], row["b_pr_auc"], row["delta_pr_auc"] = pr.get("a_pr_auc"), pr.get("b_pr_auc"), dp.get("value")
    row["delta_pr_auc_lo95"], row["delta_pr_auc_hi95"] = _lohi(dp.get("ci95"))
    row["reason"] = rec.get("reason")
    return row


def _sens_rows(sens: dict) -> list[dict]:
    rows = []

    def add(analysis: str, variant: str, recs: list, size: dict | None = None, metric: str = METRIC):
        for p in recs or []:
            r = p.get("result") or {}
            row = {"analysis": analysis, "variant": variant, "id": p.get("id"), "a": p.get("a"), "b": p.get("b"),
                   "available": p.get("available"), "metric_of_interest": metric, **(size or {}),
                   "n_statements_compared": r.get("n_statements"), "n_critical_compared": r.get("n_critical")}
            for m in ("f2", "recall"):
                d = (r.get("delta") or {}).get(m) or {}
                row[f"a_{m}"], row[f"b_{m}"] = (r.get("a") or {}).get(m), (r.get("b") or {}).get(m)
                row[f"delta_{m}"] = d.get("value")
                row[f"delta_{m}_lo95"], row[f"delta_{m}_hi95"] = _lohi(d.get("ci95"))
                row[f"delta_{m}_lo_primary"], row[f"delta_{m}_hi_primary"] = _lohi(d.get("ci_primary"))
            row["decision_at_primary_level"] = p.get("decision")  # on the metric of interest
            row["reason"] = p.get("reason")
            rows.append(row)
    for name, rec in (sens.get("label_sets") or {}).items():
        if not rec.get("available"):
            rows.append({"analysis": f"labels:{name}", "available": False, "reason": rec.get("reason")})
            continue
        add(f"labels:{name}", "thresholds_rechosen", rec.get("thresholds_rechosen"))
        add(f"labels:{name}", "thresholds_fixed", rec.get("thresholds_fixed"))
    u = sens.get("unanimous_r0")
    if u is not None:
        if u.get("available"):
            add("unanimous_r0", "main_thresholds", u.get("primaries"),
                {k: u.get(k) for k in ("n_statements", "n_critical", "n_notes")})
        else:
            rows.append({"analysis": "unanimous_r0", "available": False, "reason": u.get("reason")})
    d = sens.get("d25_subsets")
    if d is not None:
        if d.get("available"):
            for name, s in d["subsets"].items():
                add(f"d25:{name}", "main_thresholds", s["primaries"],
                    {k: s.get(k) for k in ("n_statements", "n_critical", "n_notes")}, s["metric"])
        else:
            rows.append({"analysis": "d25_subsets", "available": False, "reason": d.get("reason")})
    return rows


def tables(out: dict) -> dict[str, list[dict]]:
    t = collections.defaultdict(list)
    for name, s in out["systems"].items():
        th = s.get("thresholds") or {}
        t["thresholds"].append({"system": name, "label": s["label"], "kind": s["kind"], "available": s["available"],
                                "real_dev": th.get("real_dev"),
                                "real_dev_by_fold": json.dumps(th["real_dev_by_fold"]) if th.get("real_dev_by_fold") else None,
                                "real_test_applied": th.get("real_test_applied"), "synthetic_dev": th.get("synthetic_dev"),
                                "synthetic_dev_config": th.get("synthetic_dev_config"),
                                "synthetic_dev_note": th.get("synthetic_dev_note"), "reason": s["reason"]})
        for sp, ms in s["metrics"].items():
            for op, m in ms["operating_points"].items():
                base = {"system": name, "split": sp, "operating_point": op, "in_sample_threshold": ms["in_sample_threshold"]}
                row = {**base, "label": s["label"]}
                for k in ("n_notes", "n_statements", "n_critical", "n_pred_critical", "tp", "fp", "fn"):
                    row[k] = m[k]
                for k in ("recall", "precision", "f1", "f2"):
                    row[k] = m[k]
                    row[f"{k}_ci95_lo"], row[f"{k}_ci95_hi"] = _lohi((m.get("ci95") or {}).get(k))
                for k in ("f3", "pr_auc", "note_complete_capture", "n_notes_with_critical", "n_notes_complete", "fp_per_note"):
                    row[k] = m.get(k)
                t["systems"].append(row)
                for typ, v in m["fp_by_type"].items():
                    lo, hi = _lohi(v.get("ci95"))
                    t["fp_by_type"].append({**base, "type": typ, "fp": v["fp"], "n": v["n"], "rate": v["rate"],
                                            "rate_ci95_lo": lo, "rate_ci95_hi": hi,
                                            "fp_per_note": v["fp"] / m["n_notes"] if m["n_notes"] else None})
                for st, v in m["recall_by_subtype"].items():
                    lo, hi = _lohi(v.get("ci95"))
                    t["recall_by_subtype"].append({**base, "subtype": st, "n": v["n"], "tp": v["tp"], "recall": v["recall"],
                                                   "recall_ci95_lo": lo, "recall_ci95_hi": hi})
                for typ, v in m["confusion"].items():
                    t["confusion"].append({**base, "reference_type": typ, **v})
    t["primary"] = [_cmp_row(p, True) for p in out["primary"]]
    t["secondary"] = [_cmp_row(p, False) for p in out["secondary"]]
    t["sensitivity"] = _sens_rows(out["sensitivity"])
    for sp, a in (out.get("label_agreement") or {}).items():
        if isinstance(a, dict):
            t["label_agreement"].append({"split": sp, **{k: v for k, v in a.items() if k != "confusion"}})
    return t


def _write_csv(path: Path, rows: list[dict]) -> None:
    keys = list(dict.fromkeys(k for r in rows for k in r)) or ["empty"]
    with open(path, "w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=keys)
        w.writeheader()
        w.writerows(rows)


def _f(x, nd: int = 3, sign: bool = False) -> str:
    if x is None:
        return "—"
    return f"{x:+.{nd}f}" if sign else f"{x:.{nd}f}"


def _ci_txt(ci, sign: bool = True) -> str:
    return f"[{_f(ci[0], sign=sign)}, {_f(ci[1], sign=sign)}]" if ci else "—"


def summary_md(out: dict) -> str:
    dry = out["mode"] != "final"
    lvl = f"{100 * out['settings']['primary_level']:.2f}%"
    L = [f"# {out['what']}", ""]
    if dry:
        L += ["> **DEV DRY RUN — not the final analysis.** Thresholds, the primary-3 model choice and every number below use the "
              "same 20 real_dev notes (in-sample: optimistic for every thresholded system). No real_test file or label was read.", ""]
    lab = out["inputs"]["labels"]
    L += [f"Created {out['created']} · evaluation split **{out['evaluation_split']}** · reference labels: dev = "
          f"`{lab['dev']['set']}`" + (f", test = `{lab['test']['set']}`" if lab.get("test") else "")
          + f" · config `{out['inputs']['config']['path']}` (sha256 {out['inputs']['config']['sha256'][:12]}…) · git "
          f"{(out['inputs']['git_head'] or '—')[:10]}", ""]
    L += [f"## Primary comparisons (registered; decided on F2 with the {lvl} Bonferroni interval)", "",
          f"| | A − B | F2 A | F2 B | ΔF2 [{lvl}] | Δrecall [{lvl}] | Δprecision [{lvl}] | Decision |", "|---|---|---|---|---|---|---|---|"]
    for p in out["primary"]:
        if not p["available"]:
            L.append(f"| {p['id']} | {p['a'] or '?'} − {p['b'] or '?'} | | | | | | not available: {p['reason']} |")
            continue
        r, d = p["result"], p["result"]["delta"]
        L.append(f"| {p['id']} | {p['a_label']} − {p['b_label']} | {_f(r['a']['f2'])} | {_f(r['b']['f2'])} | "
                 f"{_f(d['f2']['value'], sign=True)} {_ci_txt(d['f2']['ci_primary'])} | {_f(d['recall']['value'], sign=True)} "
                 f"{_ci_txt(d['recall']['ci_primary'])} | {_f(d['precision']['value'], sign=True)} "
                 f"{_ci_txt(d['precision']['ci_primary'])} | **{p['decision'].replace('_', ' ')}** |")
    L += ["", "Reported next to it (95%, not the decision): ΔF2 with synthetic-dev thresholds; ΔPR-AUC (threshold-free).", ""]
    for p in out["primary"]:
        nxt = p.get("reported_next_to_it") or {}
        sd, pr = nxt.get("synthetic_dev_threshold"), nxt.get("pr_auc")
        if p["available"]:
            L.append(f"* {p['id']}: synthetic-dev thresholds ΔF2 "
                     + (f"{_f(sd['delta']['f2']['value'], sign=True)} {_ci_txt(sd['delta']['f2']['ci95'])}" if sd else "—")
                     + "; ΔPR-AUC " + (f"{_f(pr['delta_pr_auc']['value'], sign=True)} {_ci_txt(pr['delta_pr_auc']['ci95'])} "
                                       f"({_f(pr['a_pr_auc'])} vs {_f(pr['b_pr_auc'])})" if pr else "—"))
    ch = out.get("primary_3_model_choice")
    if ch:
        L += ["", f"Primary-3 model choice ({ch['rule']}; labels `{ch['labels']}`): "
              + ", ".join(f"{m} {_f(c['pr_auc_real_dev'], 4)}" for m, c in ch["candidates"].items())
              + f" → **{ch['chosen'] or 'not available'}**"
              + (f" (recorded choice: {ch['record']['chosen']}, matches: {ch['record']['matches']})" if ch.get("record") else "")]
    for n, v in (out.get("variant_choice") or {}).items():
        L.append(f"Final variant `{n}` ({v['rule']}): " + ", ".join(f"{c} {_f(r['pr_auc_real_dev'], 4)}" for c, r in v["candidates"].items())
                 + f" → **{v['chosen'] or 'not available'}**")
    for sp in ([out["evaluation_split"]] + ([DEV] if not dry else [])):
        L += ["", f"## Systems on {sp}" + (" (thresholds chosen on these notes: in-sample)" if sp == DEV else ""), "",
              "| System | Operating point | Threshold | Recall [95%] | Precision [95%] | F1 | F2 [95%] | F3 | PR-AUC | Complete capture | FP / note |",
              "|---|---|---|---|---|---|---|---|---|---|---|"]
        for name, s in out["systems"].items():
            if not s["available"] or sp not in s["metrics"]:
                continue
            th = s["thresholds"] or {}
            for op, m in s["metrics"][sp]["operating_points"].items():
                thr = {MAIN_OP: th.get("real_dev") if th.get("real_dev") is not None else (
                    "folds " + ", ".join(f"{v:.3g}" for v in (th.get("real_dev_by_fold") or {}).values())),
                    SYN_OP: th.get("synthetic_dev"), ANSWERS: "—"}[op]
                thr = f"{thr:.4g}" if isinstance(thr, float) else thr
                ci = m.get("ci95") or {}
                L.append(f"| {s['label']} | {op.replace('_', ' ')} | {thr} | {_f(m['recall'])} {_ci_txt(ci.get('recall'), False)} | "
                         f"{_f(m['precision'])} {_ci_txt(ci.get('precision'), False)} | {_f(m['f1'])} | {_f(m['f2'])} "
                         f"{_ci_txt(ci.get('f2'), False)} | {_f(m['f3'])} | {_f(m['pr_auc'])} | {_f(m['note_complete_capture'])} | "
                         f"{_f(m['fp_per_note'], 2)} |")
    L += ["", "## Secondary comparisons (95%, exploratory)", "", "| A − B | F2 A | F2 B | ΔF2 [95%] | ΔPR-AUC [95%] | Direction |",
          "|---|---|---|---|---|---|"]
    for p in out["secondary"]:
        if not p["available"]:
            L.append(f"| {p['a']} − {p['b']} | | | | | not available |")
            continue
        r, pr = p["result"], p.get("pr_auc")
        L.append(f"| {p['a_label']} − {p['b_label']} | {_f(r['a']['f2'])} | {_f(r['b']['f2'])} | "
                 f"{_f(r['delta']['f2']['value'], sign=True)} {_ci_txt(r['delta']['f2']['ci95'])} | "
                 + (f"{_f(pr['delta_pr_auc']['value'], sign=True)} {_ci_txt(pr['delta_pr_auc']['ci95'])}" if pr else "—")
                 + f" | {p['direction'].replace('_', ' ')} |")
    L += ["", "## Sensitivity analyses of the primaries (never change the primary decision)", "",
          f"| Analysis | Variant | Primary | n (critical) | Δ (metric) | 95% | {lvl} | Decision at {lvl} |", "|---|---|---|---|---|---|---|---|"]
    for row in tables(out)["sensitivity"]:
        if not row.get("available"):
            L.append(f"| {row['analysis']} | {row.get('variant', '')} | {row.get('id') or ''} | | | | | not available: {row.get('reason')} |")
            continue
        m = row["metric_of_interest"]
        L.append(f"| {row['analysis']} | {row['variant']} | {row['id']} | {row['n_statements_compared']} ({row['n_critical_compared']}) | "
                 f"{_f(row[f'delta_{m}'], sign=True)} ({m}) | [{_f(row[f'delta_{m}_lo95'], sign=True)}, {_f(row[f'delta_{m}_hi95'], sign=True)}] | "
                 f"[{_f(row[f'delta_{m}_lo_primary'], sign=True)}, {_f(row[f'delta_{m}_hi_primary'], sign=True)}] | "
                 f"{(row['decision_at_primary_level'] or '').replace('_', ' ')} |")
    agr = out.get("label_agreement") or {}
    if agr and "unavailable" not in agr:
        L += ["", "## Reference labels vs silver", "", "| Split | n | binary agreement | κ binary | six-way agreement | κ six-way | CRITICAL ref / silver |",
              "|---|---|---|---|---|---|---|"]
        for sp, a in agr.items():
            L.append(f"| {sp} | {a['n']} | {_f(a['binary_agreement'])} | {_f(a['kappa_binary'])} | {_f(a['six_way_agreement'])} | "
                     f"{_f(a['kappa_six_way'])} | {a['n_critical_reference']} / {a['n_critical_silver']} |")
    L += ["", "## Notes", ""] + [f"* {n}" for n in out["notes"]]
    if out["warnings"]:
        L += ["", "## Warnings", ""] + [f"* {w}" for w in out["warnings"]]
    return "\n".join(L) + "\n"


def write_outputs(out: dict, out_dir: Path) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "final_analysis.json").write_text(json.dumps(out, indent=1, ensure_ascii=False, allow_nan=False) + "\n",
                                                 encoding="utf-8")
    tdir = out_dir / "tables"
    tdir.mkdir(exist_ok=True)
    for name, rows in tables(out).items():
        _write_csv(tdir / f"{name}.csv", rows)
    (out_dir / "summary.md").write_text(summary_md(out), encoding="utf-8")


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", default=str(CONFIG))
    ap.add_argument("--dev-dry-run", action="store_true", help="real_dev only, in-sample (before the freeze)")
    ap.add_argument("--choose-ablation-model", action="store_true", help="the registered primary-3 model choice (real_dev)")
    ap.add_argument("--choose-variants", action="store_true",
                    help="amendment 2: the final variant per trained model (best_of systems; real_dev)")
    ap.add_argument("--dev-labels", default=None, help="dry run / choice only: another real_dev label set (e.g. silver, to "
                                                       "test the code before panel_dev exists; the choice is then not recorded)")
    ap.add_argument("--n-boot", type=int, default=None, help=f"dry run only (the final mode uses the registered {N_BOOT})")
    ap.add_argument("--out-dir", default=None, help=f"default: {OUT_FINAL} (final) or {OUT_DRY} (dry run)")
    a = ap.parse_args(argv)
    if a.choose_ablation_model or a.choose_variants:
        if a.choose_ablation_model:
            choose_only(ROOT, a.config, a.dev_labels)
        if a.choose_variants:
            choose_variants_only(ROOT, a.config, a.dev_labels)
        return
    mode = "dev_dry_run" if a.dev_dry_run else "final"
    if mode == "final" and (a.dev_labels or a.n_boot not in (None, N_BOOT)):
        raise SystemExit("--dev-labels and --n-boot are for --dev-dry-run only")
    out = run(mode, ROOT, a.config, n_boot=a.n_boot or N_BOOT, dev_labels=a.dev_labels)
    out_dir = _abs(a.out_dir, ROOT) if a.out_dir else ROOT / (OUT_FINAL if mode == "final" else OUT_DRY)
    write_outputs(out, out_dir)
    for p in out["primary"]:
        if p["available"]:
            d = p["result"]["delta"]["f2"]
            print(f"{p['id']} {p['a']} - {p['b']}: dF2 {d['value']:+.3f} {_ci_txt(d['ci_primary'])} -> {p['decision']}"
                  + ("   [DRY RUN: in-sample, real_dev]" if mode != "final" else ""))
        else:
            print(f"{p['id']}: not available ({p['reason']})")
    for w in out["warnings"]:
        print(f"warning: {w}")
    print(f"wrote {_rel(out_dir, ROOT)}/final_analysis.json, tables/*.csv, summary.md")


if __name__ == "__main__":
    main()
