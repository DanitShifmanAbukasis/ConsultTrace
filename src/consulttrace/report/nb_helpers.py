"""Helpers for the course notebooks (notebooks/01_data_exploration.ipynb, notebooks/02_baseline.ipynb).

Read-only and text-free: every function reads committed files only (ids, labels, scores and summaries; the git-ignored
MTSamples text files are never needed) and reuses the project's evaluation code, so a notebook number is the number the
project pipeline computes:
  * real_dev metrics: consulttrace.eval.final_analysis (reference labels, max-F2 thresholds, metrics, note-level bootstrap),
    exactly as its --dev-dry-run mode, without writing any file;
  * synthetic test metrics: the stored midterm files results/metrics/<system>.json, or consulttrace.eval.evaluate for the
    float32 LoRA re-scores, which have no stored file.
Test lock (consulttrace.eval.test_lock; docs/research_protocol_v2_1.md §13): nothing here opens a real_test prediction or
computes anything on real_test. `predictions()` and `reference()` refuse that split, and the real_dev evaluator reads
prediction files through final_analysis.PredStore restricted to synthetic dev and real_dev.
"""
from __future__ import annotations

import collections
import html
import json
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import pandas as pd

from consulttrace.baselines.run_classic import best_f2_threshold
from consulttrace.eval import evaluate as EV
from consulttrace.eval import final_analysis as FA

ROOT = Path(__file__).resolve().parents[3]
V1 = ROOT / "data" / "synthetic" / "v1"
PRED = ROOT / "results" / "predictions"
METRICS = ROOT / "results" / "metrics"
SYN_STATEMENTS = "data/processed/synthetic_statements.jsonl"
REAL_STATEMENTS = "data/processed/real_statements_silver_notext.jsonl"   # text-free copy (ids, metadata, silver labels)
REAL_NOTES = "data/processed/real80_notes_meta.jsonl"                  # text-free copy of the 80 real notes
DEV, TEST, SYN_DEV = "real_dev", "real_test", "dev"
OWN, REALDEV = "own", "realdev"   # operating points: the system's own (synthetic-dev threshold or answers) / real_dev max F2

TYPES = ("CRITICAL", "HISTORY", "RULED_OUT", "DONE_INPATIENT", "INPATIENT_PLAN", "OTHER")
LOOKALIKES = ("HISTORY", "RULED_OUT", "DONE_INPATIENT", "INPATIENT_PLAN")
NON_CRITICAL = LOOKALIKES + ("OTHER",)
SUBTYPES = ("MED_START", "MED_CHANGE", "FOLLOW_UP_TEST", "FOLLOW_UP_VISIT", "MONITORING", "RESTRICTION")
TYPE_NAMES = {"CRITICAL": "CRITICAL", "HISTORY": "HISTORY", "RULED_OUT": "RULED OUT", "DONE_INPATIENT": "DONE IN HOSPITAL",
              "INPATIENT_PLAN": "IN-HOSPITAL PLAN", "OTHER": "OTHER"}
TYPE_COLORS = {"CRITICAL": "#D55E00", "HISTORY": "#0072B2", "RULED_OUT": "#CC79A7", "DONE_INPATIENT": "#009E73",
               "INPATIENT_PLAN": "#E69F00", "OTHER": "#7F7F7F"}   # Okabe-Ito (colour-blind safe)
CHIP_TEXT = {"RULED_OUT": "black", "INPATIENT_PLAN": "black"}         # dark text on the two light colours
SUBTYPE_NAMES = {"MED_START": "new drug", "MED_CHANGE": "drug change", "FOLLOW_UP_TEST": "follow-up test",
                 "FOLLOW_UP_VISIT": "follow-up visit", "MONITORING": "monitoring", "RESTRICTION": "restriction"}
SYN_SPLITS = ("train", "dev", "test_id", "test_ood_generator", "test_ood_specialty")
SYN_TEST_SPLITS = ("test_id", "test_ood_generator", "test_ood_specialty")
SPLIT_NAMES = {"train": "Synthetic train", "dev": "Synthetic dev", "test_id": "Synthetic test (unseen archetypes)",
               "test_ood_generator": "Held-out writer (Qwen3.6)", "test_ood_specialty": "Held-out specialties",
               "real_dev": "Real dev", "real_test": "Real test"}
GENERATOR_NAMES = {"gemma-4-26b-a4b": "Gemma-4-26B-A4B", "gpt-oss-120b": "gpt-oss-120b", "qwen3.6-35b-a3b": "Qwen3.6-35B-A3B"}
GENERATOR_COLORS = {"gemma-4-26b-a4b": "#4C72B0", "gpt-oss-120b": "#55A868", "qwen3.6-35b-a3b": "#C44E52"}


def read_jsonl(path) -> list[dict]:
    with open(ROOT / path, encoding="utf-8") as fh:
        return [json.loads(line) for line in fh if line.strip()]


def read_json(path) -> dict:
    return json.loads((ROOT / path).read_text(encoding="utf-8"))


def plot_style() -> None:
    import matplotlib as mpl
    mpl.rcParams.update({"figure.dpi": 110, "savefig.dpi": 110, "font.size": 9.5, "axes.titlesize": 11,
                         "axes.titleweight": "bold", "axes.labelsize": 9.5, "legend.fontsize": 8.5, "xtick.labelsize": 8.5,
                         "ytick.labelsize": 8.5, "axes.spines.top": False, "axes.spines.right": False,
                         "axes.grid": True, "grid.alpha": 0.25, "figure.constrained_layout.use": True})


# ------------------------------------------------------------------------------------------------------------ synthetic
def synthetic_notes() -> pd.DataFrame:
    """One row per generated v1 note (kept or excluded), without its text (unparseable failed notes have no length)."""
    scen = {s["scenario_id"]: s for s in read_jsonl(V1 / "scenarios.jsonl")}
    rows = []
    for n in read_jsonl(V1 / "notes_final.jsonl"):
        s = scen[n["note_id"]]
        rows.append({"note_id": n["note_id"], "split": s["split"], "specialty": n["specialty"], "archetype_id": n["archetype_id"],
                     "generator": n["generator"], "note_format": s["style"]["format"], "length_bin": s["style"]["length"],
                     "n_words": n.get("n_words"), "n_statements": n.get("n_statements"), "validation": n["status"],
                     "final_status": n["final_status"], "exclude_reasons": tuple(n.get("exclude_reasons") or ()),
                     "flags": tuple(n.get("flags") or ()), "n_items": len(n["items"]),
                     "n_critical_items": sum(it["label"] == "CRITICAL" for it in n["items"])})
    return pd.DataFrame(rows)


def synthetic_statements(text: bool = False) -> pd.DataFrame:
    """The statement dataset of the kept v1 notes (data/processed/synthetic_statements.jsonl); text fields on request."""
    drop = () if text else ("text", "prev_text", "next_text")
    return pd.DataFrame([{k: v for k, v in r.items() if k not in drop} for r in read_jsonl(SYN_STATEMENTS)])


def note_statements(note_id: str) -> pd.DataFrame:
    """The statements (with text) of one synthetic note."""
    rows = [r for r in read_jsonl(SYN_STATEMENTS) if r["note_id"] == note_id]
    if not rows:
        raise KeyError(f"{note_id} is not a kept synthetic note")
    return pd.DataFrame(rows)


def example_note_id(split: str = "dev") -> str:
    """A clean kept note of `split` in which one drug or test of a CRITICAL item recurs under the most look-alike labels
    (the rule of the midterm deck's example: no flags, every item sentence found verbatim, length near 330 words)."""
    scen = {s["scenario_id"]: s for s in read_jsonl(V1 / "scenarios.jsonl")}
    best = None
    for n in read_jsonl(V1 / "notes_final.jsonl"):
        if n["final_status"] != "keep" or n["status"] != "pass" or n.get("flags") or scen[n["note_id"]]["split"] != split:
            continue
        if not all(it.get("match") == "exact" for it in n["items"]):
            continue
        for crit in (it for it in n["items"] if it["label"] == "CRITICAL" and it.get("entity")):
            k = len({it["label"] for it in n["items"] if it["label"] != "CRITICAL" and it.get("entity") == crit["entity"]})
            score = (k, -abs(n["n_words"] - 330), n["note_id"])
            if k and (best is None or score > best):
                best = score
    if best is None:
        raise LookupError(f"no example note in {split}")
    return best[2]


def note_table_html(st: pd.DataFrame) -> str:
    """One note as a compact HTML table (inline styles only, so it renders in Jupyter and on GitHub)."""
    td = "padding:2px 6px;border-bottom:1px solid #e3e3e3;vertical-align:top;text-align:left"
    head = "".join(f'<th style="{td};font-weight:bold">{h}</th>' for h in ("#", "section", "statement", "label", "planted"))
    rows = []
    for i, r in enumerate(st.itertuples(index=False), 1):
        col = TYPE_COLORS[r.type]
        lab = TYPE_NAMES[r.type] + (f" · {SUBTYPE_NAMES.get(r.subtype, r.subtype)}" if r.binary and r.subtype else "")
        chip = (f'<span style="background:{col};color:{CHIP_TEXT.get(r.type, "white")};border-radius:3px;padding:0 5px;'
                f'white-space:nowrap;'
                f'font-weight:{"bold" if r.binary else "normal"}">{html.escape(lab)}</span>')
        stmt = html.escape(r.text)
        if r.binary:
            stmt = f"<b>{stmt}</b>"
        rows.append(f'<tr><td style="{td};color:#777">{i}</td>'
                    f'<td style="{td};color:#555;font-size:85%">{html.escape(r.section or "—")}</td>'
                    f'<td style="{td}">{stmt}</td><td style="{td}">{chip}</td>'
                    f'<td style="{td};text-align:center">{"✓" if r.planted else ""}</td></tr>')
    return (f'<table style="border-collapse:collapse;font-size:12px;line-height:1.35"><thead><tr>{head}</tr></thead>'
            f'<tbody>{"".join(rows)}</tbody></table>')


# --------------------------------------------------------------------------------------------------- real notes (no text)
def real_notes() -> pd.DataFrame:
    return pd.DataFrame(read_jsonl(REAL_NOTES))


def real_statements() -> pd.DataFrame:
    """Ids, metadata and silver labels of the 4,592 real statements (text-free copy)."""
    return pd.DataFrame(read_jsonl(REAL_STATEMENTS))


def real_labels(label_set: str) -> pd.DataFrame:
    """data/real/labels/real80_<label_set>.jsonl (statement ids and labels only)."""
    return pd.DataFrame(read_jsonl(f"data/real/labels/real80_{label_set}.jsonl"))


def _statement_meta() -> dict:
    return {r["statement_id"]: {"note_id": r["note_id"], "split": r["split"], "specialty_group": r.get("specialty_group")}
            for r in read_jsonl(REAL_STATEMENTS)}


def reference(label_set: str = "panel_dev", split: str = DEV) -> dict:
    """{statement_id: reference row} of the real_dev statements under `label_set`, built by
    final_analysis.load_reference (the registered reference). real_test is refused (test lock)."""
    if split != DEV:
        raise PermissionError(f"test lock: only {DEV} reference labels are read in the notebooks (asked: {split})")
    ref, _ = FA.load_reference(label_set, [DEV], ROOT, meta=_statement_meta())
    return ref[DEV]


def label_agreement(ref: dict, other: dict) -> dict:
    """Six-way and binary agreement and Cohen's kappa (final_analysis.label_agreement; confusion rows = `ref`)."""
    return FA.label_agreement(ref, other)


# ------------------------------------------------------------------------------------------------------ systems
G_RULE, G_CLASSIC, G_PROMPT, G_ZERO, G_FT = ("trivial / rule", "classic ML (synthetic train)", "prompted LLM (no training)",
                                             "zero-shot scorer (untrained twin)", "fine-tuned (synthetic train)")


@dataclass(frozen=True)
class System:
    key: str
    label: str
    group: str
    kind: str                      # answers (no threshold) | scored (one folder) | ensemble (mean score of the folders)
    folders: tuple
    short: str = ""

    @property
    def scored(self) -> bool:
        return self.kind != "answers"


def _have(folder: str, splits=(SYN_DEV, DEV)) -> bool:
    d = PRED / folder
    return (d / "config.json").is_file() and all((d / f"{sp}.jsonl").is_file() for sp in splits)


def baseline_systems() -> tuple[list[System], list[str]]:
    """The systems of notebook 02 whose prediction files are present, and a note for each optional one that is not."""
    S = [System("majority", "Majority class (never CRITICAL)", G_RULE, "answers", ("majority",), "Majority"),
         System("rules_section", "R1: plan-section rule", G_RULE, "answers", ("rules_section",), "R1 rule"),
         System("rules_section_cues", "R2: section + cue rule (cue score)", G_RULE, "scored", ("rules_section_cues",), "R2 rule"),
         System("tfidf_lr", "TF-IDF + logistic regression", G_CLASSIC, "scored", ("tfidf_lr",), "TF-IDF+LR")]
    for f, lab, short in (("llm_qwen2.5-1.5b_zero", "Qwen2.5-1.5B zero-shot (JSON answer)", "Qwen-1.5B zero"),
                          ("llm_qwen2.5-1.5b_few", "Qwen2.5-1.5B few-shot (JSON answer)", "Qwen-1.5B few"),
                          ("llm_llama70b_zero", "Llama-3.3-70B zero-shot", "Llama-70B zero"),
                          ("llm_llama70b_few", "Llama-3.3-70B few-shot", "Llama-70B few"),
                          ("llm_llama70b_rules_zero", "Llama-3.3-70B zero-shot + labelling rules", "Llama-70B rules"),
                          ("llm_gptoss120b_zero", "gpt-oss-120B zero-shot", "gpt-oss-120B zero")):
        S.append(System(f, lab, G_PROMPT, "answers", (f,), short))
    notes = []
    S.append(System("qwen2.5-1.5b_yesno_zero", "Qwen2.5-1.5B zero-shot yes/no score (bf16 scores)", G_ZERO, "scored",
                    ("qwen2.5-1.5b_yesno_zero",), "Qwen twin (bf16)"))
    if _have("qwen2.5-1.5b_yesno_zero_fp32"):
        S.append(System("qwen2.5-1.5b_yesno_zero_fp32", "Qwen2.5-1.5B zero-shot yes/no score (float32 scores)", G_ZERO,
                        "scored", ("qwen2.5-1.5b_yesno_zero_fp32",), "Qwen twin (fp32)"))
    else:
        notes.append("qwen2.5-1.5b_yesno_zero_fp32 (the float32 re-score of the twin, protocol v2.1 §12) is not present yet: "
                     "the twin is shown with its midterm bf16 scores")
    bert = [f for f in ("bioclinicalbert", "bioclinicalbert_s14", "bioclinicalbert_s15") if _have(f)]
    for f in bert:
        seed = f.rsplit("_s", 1)[1] if "_s1" in f else "13"
        S.append(System(f, f"Bio_ClinicalBERT, seed {seed}", G_FT, "scored", (f,), f"BERT s{seed}"))
    if len(bert) > 1:
        seeds = ", ".join(f.rsplit("_s", 1)[1] if "_s1" in f else "13" for f in bert)
        S.append(System("bert_ensemble", f"Bio_ClinicalBERT, mean score of seeds {seeds}", G_FT, "ensemble", tuple(bert),
                        "BERT ensemble"))
    lora = [f"qwen2.5-1.5b_lora_fp32_s{s}" for s in (13, 14, 15)]
    have = [f for f in lora if _have(f)]
    notes += [f"{f} (float32 LoRA re-score) is not present yet" for f in lora if f not in have]
    for f in have:
        seed = f.rsplit("_s", 1)[1]
        S.append(System(f, f"Qwen2.5-1.5B + LoRA, seed {seed} (float32 scores)", G_FT, "scored", (f,), f"LoRA s{seed}"))
    if len(have) > 1:
        seeds = ", ".join(f.rsplit("_s", 1)[1] for f in have)
        S.append(System("lora_ensemble", f"Qwen2.5-1.5B + LoRA, mean score of seeds {seeds}", G_FT, "ensemble", tuple(have),
                        "LoRA ensemble"))
    missing = [s.key for s in S if not all(_have(f, (DEV,)) for f in s.folders)]
    notes += [f"{k}: no real_dev prediction file" for k in missing]
    return [s for s in S if s.key not in missing], notes


def predictions(folder: str, split: str) -> dict:
    """{statement_id: row} of results/predictions/<folder>/<split>.jsonl; real_test is refused (test lock)."""
    if split == TEST:
        raise PermissionError("test lock: real_test predictions are never read in the notebooks")
    return {r["statement_id"]: r for r in read_jsonl(PRED / folder / f"{split}.jsonl")}


@dataclass
class DevResult:
    system: System
    available: bool
    reason: str | None = None
    thresholds: dict = field(default_factory=dict)   # real_dev (max F2, reference labels), synthetic_dev, synthetic_dev_config
    pr_auc: float | None = None
    ops: dict = field(default_factory=dict)          # {OWN: metrics, REALDEV: metrics} (answers: OWN only)
    scores: dict | None = None                       # {statement_id: score} on real_dev (scored systems)
    preds: dict = field(default_factory=dict)        # {OWN | REALDEV: {statement_id: 0/1}}
    own_pred_mismatches: int | None = None           # own operating point vs the `pred` stored in the folder
    checks: list = field(default_factory=list)


def evaluate_real_dev(systems: list[System], label_set: str = "panel_dev", n_boot: int = FA.N_BOOT,
                      seed: int = FA.SEED) -> tuple[dict, dict[str, DevResult]]:
    """Every metric of final_analysis on the real_dev statements (reference: `label_set`): for a scored system at its
    synthetic-dev max-F2 threshold (OWN) and at the max-F2 threshold on real_dev itself (REALDEV, in-sample); for a
    prompted LLM or a rule at its answers (OWN). Returns (reference, {system key: DevResult})."""
    ref = reference(label_set)
    refs = {DEV: ref}
    store = FA.PredStore(ROOT, allowed={SYN_DEV, DEV})   # the firewall: a real_test file cannot be opened
    syn = FA.SynLabels(ROOT)
    cfg = {"synthetic_statements": SYN_STATEMENTS}
    out = {}
    for s in systems:
        src = {"answers": {"pred_only": s.folders[0]}, "scored": {"scored": s.folders[0]},
               "ensemble": {"members": list(s.folders)}}[s.kind]
        b = FA.build_system(FA.parse_spec(s.key, {"label": s.label, **src}, cfg), store, refs, [DEV], syn, ROOT)
        rep = FA.system_report(b, refs, [DEV], n_boot, seed)
        if not rep["available"]:
            out[s.key] = DevResult(s, False, rep["reason"])
            continue
        m = rep["metrics"][DEV]
        ops = m["operating_points"]
        r = DevResult(s, True, thresholds=dict(rep["thresholds"] or {}), pr_auc=m["pr_auc"], checks=list(rep["checks"]))
        if s.scored:
            r.ops = {OWN: ops[FA.SYN_OP], REALDEV: ops[FA.MAIN_OP]}
            r.scores = dict(b.scores[DEV])
            r.preds = {OWN: b.preds[FA.SYN_OP][DEV], REALDEV: b.preds[FA.MAIN_OP][DEV]}
        else:
            r.ops = {OWN: ops[FA.ANSWERS]}
            r.preds = {OWN: b.answers[DEV]}
        if s.kind != "ensemble":
            stored = store.rows(s.folders[0], DEV)
            r.own_pred_mismatches = sum(int(stored[sid]["pred"]) != p for sid, p in r.preds[OWN].items())
        out[s.key] = r
    return ref, out


def real_dev_matches_stored(folder: str) -> bool:
    """True if evaluate_real_dev, run with the midterm's silver labels, reproduces the stored midterm real_dev metrics of
    `folder` (results/metrics/<folder>.json, own threshold) exactly: a check of this pipeline against consulttrace.eval."""
    s = System(folder, folder, "", "scored", (folder,))
    _, res = evaluate_real_dev([s], label_set="silver", n_boot=0)
    m, stored = res[folder].ops[OWN], read_json(METRICS / f"{folder}.json")["splits"][DEV]
    return all(m[k] == stored[k] for k in ("tp", "fp", "fn", "recall", "precision", "f2", "pr_auc", "fp_per_note"))


def _ci(m: dict, key: str = "f2") -> str:
    lo, hi = (m.get("ci95") or {}).get(key, (None, None))
    return "—" if lo is None else f"[{lo:.2f}, {hi:.2f}]"


def _thr(x) -> str:
    return "—" if x is None else f"{x:.3g}"


def dev_table(results: dict[str, DevResult]) -> pd.DataFrame:
    """Recall, precision, F2 (95% note-level bootstrap interval) and false alarms per note at both operating points."""
    rows, index = [], []
    for k, r in results.items():
        if not r.available:
            continue
        row = {("", "PR-AUC"): r.pr_auc}
        for op, head in ((OWN, "own operating point (synthetic-dev threshold / answers)"),
                         (REALDEV, "max-F2 threshold on real_dev (in-sample, optimistic)")):
            m = r.ops.get(op)
            thr = (r.thresholds.get("synthetic_dev") if op == OWN else r.thresholds.get("real_dev")) if r.system.scored else None
            row[(head, "threshold")] = _thr(thr) if m is not None else ""
            row[(head, "recall")] = m["recall"] if m else np.nan
            row[(head, "precision")] = (m["precision"] if m["n_pred_critical"] else np.nan) if m else np.nan
            row[(head, "F2")] = m["f2"] if m else np.nan
            row[(head, "F2 95% CI")] = _ci(m) if m else ""
            row[(head, "FP/note")] = m["fp_per_note"] if m else np.nan
        rows.append(row)
        index.append(r.system.label)
    df = pd.DataFrame(rows, index=pd.Index(index, name="system"))
    df.columns = pd.MultiIndex.from_tuples(df.columns)
    return df


def fmt_table(df: pd.DataFrame, digits: int = 3) -> pd.DataFrame:
    """A display copy: floats with `digits` decimals, missing values as an em dash."""
    def f(v):
        if v is None or (isinstance(v, float) and np.isnan(v)):
            return "—"
        return f"{v:.{digits}f}" if isinstance(v, (float, np.floating)) else v
    return df.map(f)


def fp_by_type(results: dict[str, DevResult], op: str) -> pd.DataFrame:
    """False positives per note by reference type at operating point `op` (rows: systems)."""
    rows = {}
    for r in results.values():
        m = r.ops.get(op) if r.available else None
        if m:
            rows[r.system.label] = {t: m["fp_by_type"][t]["fp"] / m["n_notes"] for t in NON_CRITICAL}
    return pd.DataFrame.from_dict(rows, orient="index")[list(NON_CRITICAL)]


def fp_rates(results: dict[str, DevResult], op: str) -> pd.DataFrame:
    """Share of the reference statements of each non-critical type flagged as CRITICAL ('FP / n') at `op`."""
    rows = {}
    for r in results.values():
        m = r.ops.get(op) if r.available else None
        if m:
            rows[r.system.label] = {TYPE_NAMES[t]: f"{v['fp']}/{v['n']} ({100 * v['rate']:.0f}%)"
                                    for t, v in m["fp_by_type"].items()}
    return pd.DataFrame.from_dict(rows, orient="index")


def lono_threshold(scores: dict, ref: dict) -> dict:
    """Leave-one-note-out threshold: each real_dev note is classified with the max-F2 threshold of the other notes
    (best_f2_threshold, as the registered analysis); the pooled predictions are scored with final_analysis.split_metrics."""
    by_note = collections.defaultdict(list)
    for sid, g in ref.items():
        by_note[g["note_id"]].append(sid)
    preds = {}
    for note, sids in by_note.items():
        rest = [sid for sid in ref if ref[sid]["note_id"] != note]
        t = best_f2_threshold(np.array([scores[s] for s in rest]), np.array([ref[s]["binary"] for s in rest]))
        preds.update({s: int(scores[s] >= t) for s in sids})
    return FA.split_metrics(ref, preds, scores, n_boot=0)


# ---------------------------------------------------------------------------------------------- synthetic test metrics
def _synthetic_gold() -> dict:
    keep = ("statement_id", "note_id", "split", "specialty", "generator", "binary", "type", "planted")
    return {r["statement_id"]: {k: r.get(k) for k in keep} for r in read_jsonl(SYN_STATEMENTS)}


def synthetic_test_metrics(folders: list[str], splits=SYN_TEST_SPLITS) -> tuple[dict, dict]:
    """Synthetic test metrics per prediction folder on the common 60-note subsets ('<split>@llm60', the notes every system
    was scored on): the stored midterm file results/metrics/<folder>.json when it exists, otherwise computed with
    consulttrace.eval.evaluate.evaluate_model (no stored file: the float32 LoRA re-scores). Returns ({folder: {split:
    metrics}}, {folder: "stored" | "computed"})."""
    out, source, gold, subsets = {}, {}, None, None
    for f in folders:
        p = METRICS / f"{f}.json"
        if p.is_file():
            sp = json.loads(p.read_text(encoding="utf-8"))["splits"]
            out[f] = {s: sp.get(f"{s}@llm60") for s in splits}
            source[f] = "stored (midterm)"
            continue
        if gold is None:
            gold, subsets = _synthetic_gold(), EV.subset_notes()
        res = EV.evaluate_model(f, gold, n_boot=0, subsets=subsets, splits=list(splits))
        out[f] = {s: res["splits"].get(f"{s}@llm60") for s in splits}
        source[f] = "computed here (consulttrace.eval.evaluate)"
    return out, source


def recompute_matches_stored(folder: str, splits=SYN_TEST_SPLITS) -> bool:
    """True if evaluate_model reproduces the stored midterm metrics of `folder` exactly (point estimates)."""
    stored = json.loads((METRICS / f"{folder}.json").read_text(encoding="utf-8"))["splits"]
    res = EV.evaluate_model(folder, _synthetic_gold(), n_boot=0, subsets=EV.subset_notes(), splits=list(splits))["splits"]
    keys = ("tp", "fp", "fn", "recall", "precision", "f1", "f2", "pr_auc")
    return all(res[s][k] == stored[s][k] for s in res for k in keys if k in stored[s])
