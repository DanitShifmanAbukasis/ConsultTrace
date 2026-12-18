"""Helpers for the course notebooks (notebooks/01_data_exploration.ipynb, notebooks/02_baseline.ipynb,
notebooks/03_experiments.ipynb).

Read-only and text-free: every function reads committed files only (ids, labels, scores and summaries; the git-ignored
MTSamples text files are never needed) and reuses the project's evaluation code, so a notebook number is the number the
project pipeline computes:
  * real_dev metrics: consulttrace.eval.final_analysis (reference labels, max-F2 thresholds, metrics, note-level bootstrap),
    exactly as its --dev-dry-run mode, without writing any file;
  * synthetic test metrics: the stored midterm files results/metrics/<system>.json, or consulttrace.eval.evaluate for the
    float32 LoRA re-scores, which have no stored file;
  * final results (notebook 03): the output of the registered final analysis, results/final/final_analysis.json (or its dev
    dry run until it exists), and the other result files of the final phase, read as they are (`FinalSource`).
Test lock (consulttrace.eval.test_lock; docs/research_protocol_v2_1.md §13): nothing here opens a real_test prediction or
computes anything on real_test. `predictions()` and `reference()` refuse that split, and the real_dev evaluator reads
prediction files through final_analysis.PredStore restricted to synthetic dev and real_dev. Notebook 03's real_test numbers
are read from the final analysis' output file, which the final runner writes under the test lock.
Notebook output: imported in a Jupyter kernel, the module makes figures render inline (inline_figures) and prints warnings
with repository-relative file names (relative_warning_paths); in plain Python it changes nothing.
"""
from __future__ import annotations

import collections
import hashlib
import html
import json
import re
import sys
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


# ------------------------------------------------------------------------------------------------------- notebook output
INLINE_BACKEND = "module://matplotlib_inline.backend_inline"
NON_INTERACTIVE_BACKENDS = ("agg", "cairo", "pdf", "pgf", "ps", "svg", "template")   # backends that cannot show a figure


def _kernel_shell():
    """The IPython shell of a Jupyter kernel (nbconvert, JupyterLab, VS Code); None in plain Python and in the IPython
    terminal. IPython is not imported here: a kernel has always loaded it."""
    ipython = sys.modules.get("IPython")
    ip = ipython.get_ipython() if ipython is not None else None
    return ip if getattr(ip, "kernel", None) is not None else None


def inline_figures() -> bool:
    """In a Jupyter kernel, make plt.show() draw into the notebook. If the active matplotlib backend cannot show a figure —
    Agg, selected when consulttrace.report.final_figures is imported (so that the deck builder and its CLI stay headless),
    or by MPLBACKEND=Agg in the environment, which ipykernel keeps instead of its inline default — switch to the inline
    backend and register IPython's display hooks for it, as `%matplotlib inline` does. An interactive backend chosen in the
    notebook (inline, widget, ...) is kept, and outside a kernel (scripts, the deck builder, tests) nothing changes.
    Returns True if figures are shown inline."""
    ip = _kernel_shell()
    if ip is None:
        return False
    import matplotlib
    if matplotlib.get_backend().lower() in NON_INTERACTIVE_BACKENDS:
        ip.enable_matplotlib("inline")
    return matplotlib.get_backend() in ("inline", INLINE_BACKEND)


def _display_path(filename) -> str:
    """A file name without its machine-specific part: relative to the repository root; else from site-packages on; else
    '<cell>' for a notebook cell (ipykernel compiles each cell to a temporary file); else the bare file name."""
    p = str(filename)
    try:
        return Path(p).resolve().relative_to(ROOT).as_posix()
    except (ValueError, OSError):
        pass
    m = re.search(r"[/\\](?:site|dist)-packages[/\\]", p)
    if m:
        return "<site-packages>/" + p[m.end():].replace("\\", "/")
    return "<cell>" if re.search(r"[/\\]ipykernel_\d+[/\\]", p) else Path(p).name


def relative_warning_paths() -> None:
    """In a Jupyter kernel, print warnings with the file names of _display_path, so that no machine-specific path (the
    checkout, the virtual environment, the kernel's temporary cell files) can reach a committed notebook output."""
    import linecache
    import warnings
    if _kernel_shell() is None or getattr(warnings.formatwarning, "relative_paths", False):
        return
    original = warnings.formatwarning

    def formatwarning(message, category, filename, lineno, line=None):
        if line is None:                     # read the source line while the real file name is still known
            line = linecache.getline(filename, lineno)
        return original(message, category, _display_path(filename), lineno, line)

    formatwarning.relative_paths = True
    warnings.formatwarning = formatwarning


inline_figures()
relative_warning_paths()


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
                          ("llm_gptoss120b_zero", "gpt-oss-120b zero-shot", "gpt-oss-120b zero")):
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


# ======================================================================================================================
# Notebook 03: the registered final analysis and the other result files of the final phase
# ======================================================================================================================
# Every real_test number of notebook 03 comes from the final runner's output file; nothing below opens a real_test
# prediction or label file. Until results/final/final_analysis.json exists, the notebook reads the runner's dev dry run
# (same schema; thresholds and metrics in-sample on real_dev) and every output says so (FinalSource.banner).
FINAL_ANALYSIS = "results/final/final_analysis.json"
DRY_RUN_ANALYSIS = "results/final/dev_dry_run/final_analysis.json"
TEST_READ_LOG = "logs/test_label_reads.jsonl"
VARIANT_RECORD = "results/final/variant_choice.json"
ABLATION_RECORD = "results/final/ablation_model_choice.json"
TEACHER_SUMMARY = "data/real/distill/teacher_summary.json"
POOL_MANIFEST = "data/real/distill/pool_manifest.json"
LATENCY = "results/final/latency.json"
POSTHOC = "results/final/posthoc_dev_checks.json"      # post-hoc real_dev checks (consulttrace.eval.posthoc_dev)
PANEL_STATS = {"synthetic check": "data/synthetic/panel_validation/final/stats.json",
               "real_dev": "data/real/panel/dev/final/stats.json", "real_test": "data/real/panel/test/final/stats.json"}
PANEL_OPEN_WEIGHT = "results/final/panel_open_weight_check.json"   # optional open-weight check of round 0 (real_dev)
V2_ACCEPTANCE = "data/synthetic/v2/acceptance.json"
INVARIANCE_LOGS = {"bfloat16": "results/experiment_logs/invariance_bf16.json",
                   "float32": "results/experiment_logs/invariance_fp32.json"}
STAGE2_RESULTS = "results/stage2/stage2_results.json"

G_V1, G_TUNE, G_ARM = "trained on synthetic v1", "tuning variant (T1, T2)", "look-alike ablation arm (P3)"
G_S, G_D, G_R = "+ real_dev notes (S, cross-fitted)", "+ LLM-labelled real notes (D)", "relabelling ablation (R)"
G_SEED = "single seed"
TRAINED = (G_V1, G_TUNE, G_ARM, G_S, G_D, G_R)
FINAL_GROUP_COLORS = {G_PROMPT: "#C44E52", G_ZERO: "#DD8452", G_V1: "#4C72B0", G_TUNE: "#8172B3", G_ARM: "#937860",
                      G_S: "#2A9D8F", G_D: "#55A868", G_R: "#8C8C8C", G_SEED: "#4C72B0"}
DECISION_TEXT = {"a_better": "A better", "b_better": "B better", "no_significant_difference": "no significant difference"}
DECISION_COLORS = {"a_better": "#009E73", "b_better": "#D55E00", "no_significant_difference": "#8C8C8C"}
DRY_RUN_COLOR, FINAL_COLOR = "#B00020", "#1B5E20"
LOOKALIKE_ORDER = ("INPATIENT_PLAN", "DONE_INPATIENT", "HISTORY", "RULED_OUT", "OTHER")
SENSITIVITY_SETS = {"silver": "silver labels", "panel_r0maj": "panel first-round majority"}
D25_NAMES = {"without_a1_decided": "D25: without statements decided by rule A1",
             "both_annotators_critical": "D25: positives both silver annotators called CRITICAL",
             "adjudication_decided_positives": "D25: positives decided by adjudication",
             "screened_yes_notes": "D25: notes screened 'yes' only",
             "without_uncertain": "D25: without uncertain silver labels"}
SECONDARY_THEMES = ("final variants (tuning grid)", "trained ensembles vs prompted LLMs", "Llama-70B with 2 real_dev notes",
                    "S: + real_dev notes (cross-fitted)", "D: + Llama-labelled real notes (distillation)",
                    "R: relabelling ablation")


def final_figures():
    """consulttrace.report.final_figures (the final deck's loaders and display names). That module selects matplotlib's Agg
    backend when it is imported, which keeps the deck builder and its CLI headless; in a notebook the inline backend is
    selected again right after (inline_figures), so that the notebook's figures are still shown. Plain Python keeps Agg."""
    from consulttrace.report import final_figures as ff
    inline_figures()
    return ff


def final_group(name: str, kind: str | None) -> str:
    """The family of a final-analysis system, from its registered name (configs/final_analysis.yaml) and kind."""
    if kind == "pred_only":
        return G_PROMPT
    if name == "lora_twin":
        return G_ZERO
    for pattern, group in ((r"(lora|bert)_s\d+", G_SEED), (r".+_(T\d|best)", G_TUNE), (r".+_lookalikes_.+", G_ARM),
                           (r".+_S", G_S), (r".+_D", G_D), (r".+_R\d", G_R)):
        if re.fullmatch(pattern, name):
            return group
    return G_V1


@dataclass
class FinalSystem:
    name: str
    label: str                     # display name as on the final slides (final_figures), else the analysis' label
    group: str
    kind: str                      # scored | ensemble | pred_only | crossfit
    available: bool
    reason: str | None
    rec: dict                      # the system's record in the analysis file
    same_as: str | None = None     # an earlier system with the same predictions (e.g. lora_R0 = lora)
    seed_of: str | None = None     # the seed ensemble this single seed is a member of

    @property
    def scored(self) -> bool:
        return self.kind != "pred_only"

    @property
    def output(self) -> str:
        n = len(self.rec.get("prediction_dirs") or [])
        return {"pred_only": "answers (prompted)", "ensemble": f"mean score of {n} seeds",
                "crossfit": f"2-fold cross-fit, {n} models"}.get(self.kind, "score of one model")


class FinalSource:
    """The final-analysis output the notebook reads (consulttrace.eval.final_analysis, schema 1): the registered final
    analysis when results/final/final_analysis.json exists, otherwise its dev dry run. `inp` is the final deck's loader
    (final_figures.Inputs) on the same file: the slides' display names and the other result files of the final phase."""

    def __init__(self, rel: str | None = None):
        self.path = rel or (FINAL_ANALYSIS if (ROOT / FINAL_ANALYSIS).is_file() else DRY_RUN_ANALYSIS)
        raw = (ROOT / self.path).read_bytes()
        self.sha256 = hashlib.sha256(raw).hexdigest()
        self.fa = json.loads(raw)
        self.ff = final_figures()
        self.inp = self.ff.Inputs(ROOT, analysis=ROOT / self.path)
        self.systems = self._systems()

    def _systems(self) -> dict[str, FinalSystem]:
        recs = self.fa.get("systems") or {}
        member_of, first, out = {}, {}, {}
        for n, r in recs.items():
            if r.get("kind") in ("ensemble", "crossfit"):
                for d in r.get("prediction_dirs") or []:
                    member_of.setdefault(d, n)
        for n, r in recs.items():
            dirs = tuple(r.get("prediction_dirs") or ())
            s = FinalSystem(n, self.inp.label(n), final_group(n, r.get("kind")), r.get("kind"), bool(r.get("available")),
                            r.get("reason"), r)
            if dirs:
                key = (r.get("kind"), dirs, json.dumps(r.get("folds"), sort_keys=True))
                s.same_as = None if first.setdefault(key, n) == n else first[key]
            if r.get("kind") == "scored" and len(dirs) == 1 and dirs[0] in member_of:
                s.seed_of = member_of[dirs[0]]
            out[n] = s
        return out

    # ------------------------------------------------------------------------------------------------ the data source
    @property
    def dry_run(self) -> bool:
        return self.fa.get("mode") != "final"

    @property
    def split(self) -> str:
        return self.fa.get("evaluation_split") or DEV

    @property
    def reference(self) -> dict:
        """The reference labels of the evaluation split: {set, n_statements, n_notes, n_critical}."""
        lab = (((self.fa.get("inputs") or {}).get("labels") or {}).get("test" if self.split == TEST else "dev")) or {}
        return {"set": lab.get("set"), **((lab.get("splits") or {}).get(self.split) or {})}

    @property
    def banner(self) -> str:
        r = self.reference
        if self.dry_run:
            return f"DEV DRY RUN — in-sample on {r.get('n_notes', '?')} {self.split} notes, not the final result"
        return (f"FINAL ANALYSIS — {self.split}: {r.get('n_notes', '?')} notes, {r.get('n_critical', '?')} CRITICAL "
                "statements (AI-panel labels), scored once after the systems freeze")

    def banner_html(self) -> str:
        col, bg = (DRY_RUN_COLOR, "#FDECEE") if self.dry_run else (FINAL_COLOR, "#E8F5E9")
        if self.dry_run:
            note = ("Every threshold in this notebook was fitted on the same notes it is scored on (optimistic), and no "
                    "real_test file was read. Re-executed after the registered final analysis has written "
                    f"<code>{FINAL_ANALYSIS}</code>, the notebook reads that file instead, without any edit.")
        else:
            note = ("Thresholds were fixed on real_dev before the systems freeze and the real_test labels were frozen after "
                    f"it (test lock). Source: <code>{self.path}</code>, created {html.escape(str(self.fa.get('created')))}.")
        return (f'<div style="border:2px solid {col};background:{bg};color:{col};padding:8px 12px;border-radius:4px">'
                f'<b style="font-size:115%">{html.escape(self.banner)}</b><br>{note}</div>')

    def header(self, fig, title: str) -> None:
        """A figure's title, with the data source above it: the red dry-run banner or the final evaluation split."""
        fig.suptitle(title, fontweight="bold", fontsize=11)
        r = self.reference
        text = self.banner if self.dry_run else (f"FINAL ANALYSIS — {self.split}, {r.get('n_notes', '?')} notes, AI-panel "
                                                 "labels")
        fig.text(0.5, 1.0, text, ha="center", va="bottom", fontsize=10, fontweight="bold",
                 color=DRY_RUN_COLOR if self.dry_run else FINAL_COLOR)

    # ------------------------------------------------------------------------------------------------------ systems
    def op(self, name: str, which: str = "main", split: str | None = None) -> dict | None:
        """Metrics of a system on `split` (default: the evaluation split) at its main operating point (a scored system's
        real-dev threshold, a prompted LLM's answers) or, with which="synthetic", at its synthetic-dev threshold."""
        s = self.systems.get(name)
        if not (s and s.available):
            return None
        ops = ((s.rec.get("metrics") or {}).get(split or self.split) or {}).get("operating_points") or {}
        return ops.get(FA.SYN_OP) if which == "synthetic" else ops.get(FA.MAIN_OP) or ops.get(FA.ANSWERS)

    def pr_auc(self, name: str, split: str | None = None):
        s = self.systems.get(name)
        if not (s and s.available):
            return None
        return ((s.rec.get("metrics") or {}).get(split or self.split) or {}).get("pr_auc")

    def distinct(self) -> list[FinalSystem]:
        """The available systems with predictions of their own: no single seed, no second name for the same predictions."""
        return [s for s in self.systems.values() if s.available and not s.same_as and not s.seed_of and self.op(s.name)]

    def ranked(self, groups=None) -> list[FinalSystem]:
        """distinct(), optionally only the given families, by F2 on the evaluation split (highest first)."""
        return sorted((s for s in self.distinct() if groups is None or s.group in groups),
                      key=lambda s: -self.op(s.name)["f2"])

    def by_folders(self) -> list[FinalSystem]:
        """Every available system once per set of prediction folders — the single seeds of the seed ensembles included, a
        second name for the same predictions (e.g. a final variant that is v1) not — by F2 on the evaluation split."""
        return sorted((s for s in self.systems.values() if s.available and not s.same_as and self.op(s.name)),
                      key=lambda s: -self.op(s.name)["f2"])

    def best(self, groups=None) -> FinalSystem | None:
        r = self.ranked(groups)
        return r[0] if r else None

    def headline(self) -> list[FinalSystem]:
        """distinct() restricted to the final deck's headline systems (final_figures.MAIN_SET: the prompted LLMs, the
        untrained twin, the registered v1 systems, their final variants, S and D), as in the README; a system that the
        analysis reports under several names counts once."""
        main, alias = set(self.ff.MAIN_SET), self.aliases()
        return [s for s in self.distinct() if s.name in main or main.intersection(alias.get(s.name, ()))]

    def main_trained(self) -> FinalSystem | None:
        """Our main trained system, as in the README and the final deck: the highest F2 among the headline systems trained
        on our synthetic notes. The tuning candidates, the P3 look-alike arms and the R ablations are not candidates for it
        (picking the highest of every trained variant on the evaluation notes would be an optimistic choice)."""
        rows = sorted((s for s in self.headline() if s.group in TRAINED), key=lambda s: -self.op(s.name)["f2"])
        return rows[0] if rows else None

    @property
    def baseline(self) -> FinalSystem | None:
        """The registered comparator of the secondary comparisons (configs/final_analysis.yaml: Llama-3.3-70B zero-shot)."""
        return self.systems.get(self.inp.baseline())

    def key_systems(self) -> list[FinalSystem]:
        """The system with the highest F2, the main trained system and the baseline, each once."""
        out = []
        for s in (self.best(), self.main_trained(), self.baseline):
            if s and s.available and s.name not in [x.name for x in out]:
                out.append(s)
        return out

    def short(self, name: str) -> str:
        """The slides' short name."""
        return self.inp.short(name)

    def threshold(self, name: str) -> str:
        """The real-dev threshold behind the main operating point on the evaluation split (cross-fitted: one per fold on
        real_dev, their mean on real_test); '—' for a prompted LLM."""
        s = self.systems[name]
        t = s.rec.get("thresholds") or {}
        if not s.scored:
            return "—"
        if self.split == TEST and t.get("real_test_applied") is not None:
            return f"{t['real_test_applied']:.3g}"
        if t.get("real_dev") is not None:
            return f"{t['real_dev']:.3g}"
        folds = t.get("real_dev_by_fold") or {}
        return ("folds " + " / ".join(f"{v:.3g}" for _, v in sorted(folds.items()))) if folds else "—"

    def aliases(self) -> dict[str, list[str]]:
        """{system: the other names under which the analysis reports the same predictions}."""
        out = collections.defaultdict(list)
        for s in self.systems.values():
            if s.same_as:
                out[s.same_as].append(s.name)
        return dict(out)

    def marked(self, s: FinalSystem) -> str:
        """The display name with ★ (highest F2), ◆ (the main trained system) and '(baseline)'."""
        best, main, base = self.best(), self.main_trained(), self.baseline
        lab = s.label
        if best and s.name == best.name:
            lab = "★ " + lab
        elif main and s.name == main.name:
            lab = "◆ " + lab
        return lab + (" (baseline)" if base and s.name == base.name else "")


# ---------------------------------------------------------------------------------------------------------- formatting
def num(x, nd: int = 3) -> str:
    """A number with `nd` decimals; None or NaN as an em dash."""
    return "—" if x is None or (isinstance(x, float) and np.isnan(x)) else f"{x:.{nd}f}"


def ci_text(ci, nd: int = 2, signed: bool = False) -> str:
    if not ci or ci[0] is None or ci[1] is None:
        return "—"
    f = "{:" + ("+" if signed else "") + f".{nd}f}}"
    return f"[{f.format(ci[0])}, {f.format(ci[1])}]"


def est_ci(m: dict | None, key: str = "f2", nd: int = 2) -> str:
    """'0.64 [0.47, 0.75]': a metric with its 95% note-level bootstrap interval."""
    if not m or m.get(key) is None:
        return "—"
    return f"{m[key]:.{nd}f} {ci_text((m.get('ci95') or {}).get(key), nd)}"


def delta_ci(d: dict | None, interval: str = "ci_primary", nd: int = 2) -> str:
    """'+0.19 [+0.02, +0.34]': a comparison's difference with its interval (ci_primary: 98.33%; ci95: 95%)."""
    if not d or d.get("value") is None:
        return "—"
    return f"{d['value']:+.{nd}f} {ci_text(d.get(interval), nd, signed=True)}"


def share_text(x) -> str:
    """A share as a percentage; '<1%' and '>99%' instead of rounding a non-zero share to 0% or 100%."""
    return "<1%" if 0 < x < 0.005 else ">99%" if 0.995 < x < 1 else f"{100 * x:.0f}%"


def precision_of(m: dict):
    """Precision, or NaN when nothing is flagged (undefined)."""
    return m["precision"] if m.get("n_pred_critical") else np.nan


def direction(ci) -> str:
    """a_better / b_better / no_significant_difference: where an interval of A − B lies (final_analysis.decide)."""
    return FA.decide(ci)


def short_reason(reason) -> str:
    """Why a system or comparison is not available, compactly (missing prediction folders = not run yet)."""
    if not reason:
        return ""
    if "same system on both sides" in str(reason):
        return "the same predictions on both sides (the v1 version is the final variant)"
    out = []
    for part in str(reason).split("; "):
        head, _, why = part.partition(": ")
        if part.startswith("prediction folder(s) not found"):
            out.append("not run (prediction folders missing)")
        elif why.startswith("prediction folder(s) not found"):
            out.append(f"{head} not run (prediction folders missing)")
        else:
            out.append(part if len(part) <= 120 else part[:117] + "…")
    return "; ".join(out)


def _sha(rel) -> str | None:
    p = ROOT / rel
    return hashlib.sha256(p.read_bytes()).hexdigest() if p.is_file() else None


def _created(d) -> str | None:
    if not isinstance(d, dict):
        return None
    for k in ("created", "created_at", "generated_at"):
        if d.get(k):
            return str(d[k])
    return (d.get("meta") or {}).get("created")


def _match(rel, sha) -> str:
    if not rel or not sha:
        return ""
    cur = _sha(rel)
    return " (file not present)" if cur is None else " (= the file present)" if cur == sha else " (DIFFERS from the file present)"


def forest(ax, rows: list[dict], xlabel: str, ylabels: bool = True, fmt: str = "{:+.2f}") -> None:
    """A forest plot from the top, one row per dict {label, value, lo, hi, color[, marker][, bold]}; {label, header: True}
    is a group title; a row without a value reads 'not available'. Dashed line at 0."""
    for i, r in enumerate(rows):
        if r.get("header"):
            continue
        if r.get("value") is None:
            ax.text(0, i, "not available", ha="center", va="center", fontsize=8, color="#777777", style="italic")
            continue
        if r.get("lo") is not None:
            ax.plot([r["lo"], r["hi"]], [i, i], color=r["color"], lw=2.2, solid_capstyle="butt")
        ax.plot(r["value"], i, r.get("marker", "o"), color=r["color"], ms=6, mec="white", mew=0.8, zorder=3)
        ax.annotate(fmt.format(r["value"]), (r["hi"] if r.get("hi") is not None else r["value"], i), xytext=(4, 0),
                    textcoords="offset points", va="center", fontsize=7.5)
    ax.axvline(0, color="#444444", lw=0.9, ls="--", zorder=0)
    ends = [abs(r[k]) for r in rows for k in ("value", "lo", "hi") if r.get(k) is not None]
    lim = max(ends, default=0.1) or 0.1
    ax.set_xlim(-1.12 * lim, 1.3 * lim)
    ax.set_ylim(len(rows) - 0.5, -0.5)
    ax.set_xlabel(xlabel)
    ax.grid(axis="y", visible=False)
    if ylabels:
        ax.set_yticks(range(len(rows)), [r["label"] for r in rows])
        for t, r in zip(ax.get_yticklabels(), rows):
            if r.get("bold") or r.get("header"):
                t.set_fontweight("bold")


# ------------------------------------------------------------------------------------------------- 1 · data source
def provenance_table(src: FinalSource) -> pd.DataFrame:
    """The analysis file read and what it records about its inputs (hashes compared with the files present, except the
    real_test labels, which the notebook never opens)."""
    fa, ins = src.fa, src.fa.get("inputs") or {}
    rows = [("analysis file read", src.path), ("its SHA-256", src.sha256), ("created (Israel time)", fa.get("created")),
            ("mode", f"{fa.get('mode')} — {fa.get('what')}"),
            ("evaluation split", f"{fa.get('evaluation_split')} ("
                                 + ("in-sample: every threshold fitted on these notes)" if fa.get("in_sample") else
                                    "thresholds fixed on real_dev)")),
            ("registered analysis", fa.get("registered")), ("schema version", fa.get("schema_version")),
            ("git commit of the run", (ins.get("git_head") or "—")[:12])]
    cfg = ins.get("config") or {}
    rows.append(("configuration", f"{cfg.get('path')} · sha256 {str(cfg.get('sha256'))[:12]}…"
                                  f"{_match(cfg.get('path'), cfg.get('sha256'))}"))
    for key, what in (("dev", "real_dev reference labels (thresholds)"), ("test", "real_test reference labels")):
        lab = (ins.get("labels") or {}).get(key)
        if not lab:
            rows.append((what, "— (dry run: no real_test label was read)" if key == "test" else "—"))
            continue
        size = "; ".join(f"{sp}: {v['n_notes']} notes, {v['n_statements']:,} statements, {v['n_critical']} CRITICAL"
                         for sp, v in (lab.get("splits") or {}).items())
        check = _match(lab.get("path"), lab.get("sha256")) if key == "dev" else " (not opened here: test lock)"
        rows.append((what, f"{lab.get('set')} · {lab.get('path')} · sha256 {str(lab.get('sha256'))[:12]}…{check} · {size}"))
    pf = ins.get("prediction_files") or {}
    kinds = collections.Counter({"dev": "synthetic dev"}.get(Path(p).stem, Path(p).stem) for p in pf)
    rows.append(("prediction files the run read", f"{len(pf)} (" + ", ".join(f"{k}: {v}" for k, v in sorted(kinds.items()))
                 + "), hashed in the analysis file"))
    fz = ins.get("freeze_manifest")
    rows.append(("systems freeze manifest", "— (dry run: before the systems freeze)" if not fz else
                 f"{fz.get('path')} · created {fz.get('created_at')} · {fz.get('n_folders_checked')} prediction folders "
                 f"checked unchanged · sha256 {str(fz.get('sha256'))[:12]}…{_match(fz.get('path'), fz.get('sha256'))}"))
    rows.append(("test lock", ins.get("test_lock") or "— (dry run: real_test not requested)"))
    reads = src.inp.test_reads()
    rows.append(("logged reads of the real_test panel labels", "none (no read log present)" if reads is None else
                 f"{reads} ({TEST_READ_LOG})"))
    cons = fa.get("dev_label_consistency")
    if cons:
        rows.append(("real_dev labels: thresholds' set vs the test set's real_dev rows",
                     f"{cons.get('n_differ')} of {cons.get('n')} statements differ"))
    warn = fa.get("warnings") or []
    gone = [m.group(1) for w in warn if (m := re.match(r"system (\S+) unavailable", w))]
    other = [w for w in warn if not re.match(r"system \S+ unavailable", w)]
    rows.append(("warnings of the run", "; ".join(([f"{len(gone)} unavailable system(s): {', '.join(gone)} (Section 2)"]
                                                  if gone else []) + other) or "none"))
    return pd.DataFrame(rows, columns=["item", "value"]).set_index("item")


def settings_table(src: FinalSource) -> pd.DataFrame:
    """The registered settings, as the run recorded them."""
    s = src.fa.get("settings") or {}
    b = s.get("beta")
    rows = [("primary metric", f"{str(s.get('metric')).upper()} of the CRITICAL class, β = {b} (recall weighs β² = {b * b} "
                               "times as much as precision in the weighted harmonic mean)"),
            ("operating point of a scored system", s.get("threshold_rule")),
            ("seed ensembles", s.get("ensemble_rule")),
            ("cross-fitted systems (S)", s.get("crossfit_rule")),
            ("prompted LLMs", "their answers: no threshold, no PR-AUC"),
            ("intervals", f"{s.get('bootstrap_unit')}-level bootstrap (paired for comparisons), {s.get('n_boot'):,} "
                          f"resamples, seed {s.get('seed')}"),
            ("the three primary comparisons", f"family α = {s.get('family_alpha')} over {s.get('n_primary')} comparisons "
                                              f"(Bonferroni) → {100 * s.get('primary_level'):.2f}% intervals; decided on "
                                              "ΔF2: 'better' only if the interval excludes 0"),
            ("every other interval", f"{100 * s.get('secondary_level'):.0f}% (exploratory)")]
    return pd.DataFrame(rows, columns=["setting", "value"]).set_index("setting")


def input_files_table() -> pd.DataFrame:
    """The other result files notebook 03 reads: SHA-256 prefix and the creation time recorded in the file."""
    items = [(VARIANT_RECORD, "final-variant choice (real_dev only, before the freeze)"),
             (ABLATION_RECORD, "primary-3 model choice (real_dev only, before the freeze)"),
             (TEACHER_SUMMARY, "distillation D: the teacher's labels (text-free summary)"),
             (POOL_MANIFEST, "distillation D: the unlabelled pool (text-free manifest)"),
             *((p, f"AI judge panel statistics: {k}") for k, p in PANEL_STATS.items()),
             (V2_ACCEPTANCE, "data-v2 acceptance check and registered decision"),
             *((p, f"batch-invariance check, {k} scoring") for k, p in INVARIANCE_LOGS.items()),
             (STAGE2_RESULTS, "Stage 2 (exploratory)"), (LATENCY, "latency and cost"),
             (POSTHOC, "post-hoc real_dev checks: matched numbers of flags, P3 training runs (exploratory)"),
             (PANEL_OPEN_WEIGHT, "AI judge panel: open-weight check of round 0 on real_dev (optional, exploratory)")]
    rows = []
    for rel, what in items:
        if not (ROOT / rel).is_file():
            rows.append({"file": rel, "content": what, "SHA-256": "—", "created": "not present"})
            continue
        rows.append({"file": rel, "content": what, "SHA-256": _sha(rel)[:12] + "…",
                     "created": _created(read_json(rel)) or "—"})
    return pd.DataFrame(rows).set_index("file")


# ------------------------------------------------------------------------------------------------- 2 · main results
def systems_table(src: FinalSource) -> pd.DataFrame:
    """Every distinct available system on the evaluation split, by F2 (main operating point)."""
    rows, index = [], []
    for s in src.ranked():
        m = src.op(s.name)
        index.append(src.marked(s))
        rows.append({"family": s.group, "output": s.output, "threshold": src.threshold(s.name), "notes": m["n_notes"],
                     "F2": num(m["f2"]), "F2 95% CI": ci_text(m["ci95"]["f2"]), "recall": num(m["recall"]),
                     "precision": num(precision_of(m)), "FP / note": num(m["fp_per_note"], 2),
                     "PR-AUC": num(src.pr_auc(s.name))})
    return pd.DataFrame(rows, index=pd.Index(index, name="system"))


# ---------------------------------------------------------------------------------------------- 3 · primaries
def primary_rows(src: FinalSource) -> list[dict]:
    """The three registered primaries as recorded: A − B at the main operating points with the 98.33% intervals."""
    out = []
    for p in src.fa.get("primary") or []:
        a, b = src.systems.get(p.get("a")), src.systems.get(p.get("b"))
        nxt = p.get("reported_next_to_it") or {}
        out.append({"id": p.get("id"), "question": p.get("question"), "a": p.get("a"), "b": p.get("b"),
                    "A": a.label if a else p.get("a_label") or p.get("a"), "B": b.label if b else p.get("b_label") or p.get("b"),
                    "short": f"{src.short(p['a']) if a else p.get('a')} − {src.short(p['b']) if b else p.get('b')}",
                    "available": bool(p.get("available")), "reason": p.get("reason"), "result": p.get("result") or {},
                    "decision": p.get("decision"), "decision_text": p.get("decision_text"),
                    "level": p.get("level") or FA.PRIMARY_LEVEL, "syn": nxt.get("synthetic_dev_threshold") or {},
                    "pr_auc": nxt.get("pr_auc") or {}})
    return out


def primary_table(src: FinalSource) -> pd.DataFrame:
    rows = []
    for p in primary_rows(src):
        r, d = p["result"], p["result"].get("delta") or {}
        lvl = f"{100 * p['level']:.2f}%"
        rows.append({"comparison (A − B)": f"{p['id']}: {p['A']} − {p['B']}",
                     "F2 A": num((r.get("a") or {}).get("f2")), "F2 B": num((r.get("b") or {}).get("f2")),
                     f"ΔF2 [{lvl}]": delta_ci(d.get("f2")), f"Δrecall [{lvl}]": delta_ci(d.get("recall")),
                     f"Δprecision [{lvl}]": delta_ci(d.get("precision")),
                     "decision (on ΔF2)": DECISION_TEXT.get(p["decision"]) if p["available"] else
                     f"not available: {short_reason(p['reason'])}",
                     "next to it: ΔF2, synthetic-dev thresholds [95%]": delta_ci((p["syn"].get("delta") or {}).get("f2"),
                                                                                  "ci95"),
                     "next to it: ΔPR-AUC [95%]": delta_ci(p["pr_auc"].get("delta_pr_auc"), "ci95")})
    return pd.DataFrame(rows).set_index("comparison (A − B)")


def sensitivity_rows(src: FinalSource) -> list[dict]:
    """Each primary in the main analysis and in every registered sensitivity analysis: {analysis, id, metric,
    n_statements, n_critical, delta (the decision metric's entry, with ci95 and ci_primary), decision, same}."""
    sens = src.fa.get("sensitivity") or {}
    main = {p.get("id"): p for p in src.fa.get("primary") or []}
    out = []

    def add(analysis: str, recs, unavailable: str | None = None):
        if unavailable is not None:
            out.append({"analysis": analysis, "id": None, "available": False, "reason": unavailable})
            return
        for p in recs or []:
            r, metric = p.get("result") or {}, p.get("metric") or FA.METRIC
            out.append({"analysis": analysis, "id": p.get("id"), "metric": metric, "available": bool(p.get("available")),
                        "reason": p.get("reason"), "n_statements": r.get("n_statements"), "n_critical": r.get("n_critical"),
                        "delta": (r.get("delta") or {}).get(metric), "decision": p.get("decision"),
                        "same": p.get("decision") == (main.get(p.get("id")) or {}).get("decision")})

    add("main analysis (AI-panel labels)", src.fa.get("primary"))
    for name, ls in (sens.get("label_sets") or {}).items():
        lab = SENSITIVITY_SETS.get(name, name)
        if not ls.get("available"):
            add(lab, None, ls.get("reason") or "not available")
            continue
        add(f"{lab}, thresholds re-chosen", ls.get("thresholds_rechosen"))
        add(f"{lab}, main thresholds", ls.get("thresholds_fixed"))
    u = sens.get("unanimous_r0")
    if u:
        add("unanimous round-0 statements only", u.get("primaries"),
            None if u.get("available") else u.get("reason") or "not available")
    d = sens.get("d25_subsets")
    if d and not d.get("available"):
        add("D25 subsets", None, d.get("reason") or "not available")
    for name, sub in ((d or {}).get("subsets") or {}).items():
        add(D25_NAMES.get(name, f"D25: {name}"), sub.get("primaries"))
    return out


def sensitivity_table(src: FinalSource) -> pd.DataFrame:
    """Analyses × primaries: Δ [98.33%] · decision; '≠' marks a decision that differs from the main analysis."""
    ids = [p.get("id") for p in src.fa.get("primary") or []]
    table = {}
    for r in sensitivity_rows(src):
        t = table.setdefault(r["analysis"], {"statements (CRITICAL)": "—", "metric": "—"})
        if r["id"] is None:
            t.update({i: f"not available: {short_reason(r['reason'])}" for i in ids})
            continue
        if r["n_statements"] is not None:
            t["statements (CRITICAL)"] = f"{r['n_statements']:,} ({r['n_critical']})"
        t["metric"] = "recall" if r["metric"] == "recall" else "F2"
        t[r["id"]] = (f"{delta_ci(r['delta'])} · {DECISION_TEXT.get(r['decision'])}{'' if r['same'] else ' ≠'}"
                      if r["available"] else f"not available: {short_reason(r['reason'])}")
    return pd.DataFrame.from_dict(table, orient="index").reindex(columns=["statements (CRITICAL)", "metric", *ids])


def sensitivity_summary(src: FinalSource) -> dict[str, dict]:
    """How each primary fares in the registered sensitivity analyses, counted as in the README: over the analyses that
    decide on F2; the positive-only D25 subsets compare recall and are kept apart. {id: {main: its main-analysis row,
    f2: the available F2 analyses, same / differ: those with the main decision / another one, same_sign: those whose ΔF2
    has the sign of the main analysis, recall: the available recall analyses}}."""
    rows = sensitivity_rows(src)
    first = rows[0]["analysis"] if rows else None
    out = {}
    for p in src.fa.get("primary") or []:
        pid = p.get("id")
        main = next((r for r in rows if r["analysis"] == first and r["id"] == pid), None)
        other = [r for r in rows if r["id"] == pid and r["analysis"] != first and r["available"] and r["delta"]]
        f2 = [r for r in other if r["metric"] == FA.METRIC]
        sign = np.sign(main["delta"]["value"]) if main and main["available"] and main["delta"] else None
        out[pid] = {"main": main, "f2": f2, "same": [r for r in f2 if r["same"]], "differ": [r for r in f2 if not r["same"]],
                    "same_sign": [r for r in f2 if sign is not None and np.sign(r["delta"]["value"]) == sign],
                    "recall": [r for r in other if r["metric"] == "recall"]}
    return out


def training_set(folder: str) -> dict | None:
    """The training set behind a prediction folder (a name or a path, '@realdev' copies included), from its training log
    results/experiment_logs/<folder>.json (a float32 re-score points to the log of the adapter it scores): {n: examples,
    pos: positives, neg: negatives, lookalikes: planted look-alike negatives (None if the log does not count them)}; None
    without a log."""
    folder = Path(folder).name.split("@")[0]
    rel = f"results/experiment_logs/{folder}.json"
    if not (ROOT / rel).is_file():
        return None
    log = read_json(rel)
    origin = (log.get("adapter_source") or {}).get("adapter_from")
    if origin and origin != folder:
        return training_set(origin)
    n, pos = log.get("n_train_examples"), log.get("n_pos")
    if n is None or pos is None:
        return None
    return {"n": n, "pos": pos, "neg": n - pos,
            "lookalikes": ((log.get("train_set") or {}).get("examples") or {}).get("n_planted_lookalike")}


def open_weight_check() -> dict | None:
    """The registered optional open-weight check of the panel's round 0 on real_dev (consulttrace.panel.open_weight_check;
    exploratory, post hoc, changes no decision) with `model_name` and `bits` taken from its model record; None without it."""
    if not (ROOT / PANEL_OPEN_WEIGHT).is_file():
        return None
    d = read_json(PANEL_OPEN_WEIGHT)
    m = d.get("model") or {}
    bits = re.search(r"(\d+)-bit", m.get("family") or "") or re.search(r"(\d+)bit", m.get("repo") or "")
    return {**d, "model_name": (m.get("repo") or m.get("key") or "").split("/")[-1].split("-Instruct")[0],
            "bits": f"{bits.group(1)}-bit" if bits else None}


def posthoc_pair(a: str, b: str) -> dict | None:
    """The post-hoc real_dev check of the pair a, b (results/final/posthoc_dev_checks.json; exploratory, no real_test file
    read): flags at the real-dev thresholds, real_dev PR-AUC and, for K = the flags of each system, both systems' top-K
    counts (action items found, false alarms by type, found by subtype); None without the file or the pair."""
    if not (ROOT / POSTHOC).is_file():
        return None
    return next((p for p in read_json(POSTHOC).get("pairs") or [] if (p.get("a"), p.get("b")) == (a, b)), None)


def posthoc_runs(system: str) -> list[dict]:
    """The training runs behind a P3 arm (posthoc_dev_checks.json §2): per seed, synthetic-dev and real_dev PR-AUC and the
    validation and training losses from the training log."""
    if not (ROOT / POSTHOC).is_file():
        return []
    return [r for r in read_json(POSTHOC).get("p3_arm_runs") or [] if r.get("system") == system]


def unusual_runs(runs: list[dict], gap: float = 0.2) -> list[dict]:
    """The runs of one system whose synthetic-dev PR-AUC lies more than `gap` below that of every other run, each with
    `others` (the other runs) and `diverged`: its validation loss ended above twice its lowest value and its highest
    training loss came after iteration 100 — a run that diverged late in training."""
    out = []
    for r in runs:
        others = [x for x in runs if x is not r]
        if others and r["synthetic_dev_pr_auc"] < min(x["synthetic_dev_pr_auc"] for x in others) - gap:
            late = (r.get("val_loss_final") is not None and bool(r.get("val_loss_min"))
                    and r["val_loss_final"] > 2 * r["val_loss_min"] and (r.get("train_loss_max_iter") or 0) > 100)
            out.append({**r, "others": others, "diverged": late})
    return out


# -------------------------------------------------------------------------------------------- 4 · secondary
def secondary_theme(a: str, b: str) -> str:
    if a.endswith("_best"):
        return SECONDARY_THEMES[0]
    if a.endswith("_D"):
        return SECONDARY_THEMES[4]
    if a.endswith("_S"):
        return SECONDARY_THEMES[3]
    if re.search(r"_R\d$", a):
        return SECONDARY_THEMES[5]
    if "realdev_shot" in a + b:
        return SECONDARY_THEMES[2]
    return SECONDARY_THEMES[1]


def secondary_rows(src: FinalSource) -> list[dict]:
    """The registered secondary comparisons (95%, exploratory), grouped by question (SECONDARY_THEMES order)."""
    out = []
    for r in src.fa.get("secondary") or []:
        a, b = src.systems.get(r.get("a")), src.systems.get(r.get("b"))
        res = r.get("result") or {}
        out.append({"theme": secondary_theme(r["a"], r["b"]), "a": r["a"], "b": r["b"],
                    "A": a.label if a else r.get("a_label") or r["a"], "B": b.label if b else r.get("b_label") or r["b"],
                    "short": f"{src.short(r['a']) if a else r['a']} − {src.short(r['b']) if b else r['b']}",
                    "available": bool(r.get("available")), "reason": r.get("reason"), "n_notes": res.get("n_notes"),
                    "f2_a": (res.get("a") or {}).get("f2"), "f2_b": (res.get("b") or {}).get("f2"),
                    "delta": (res.get("delta") or {}).get("f2"), "pr_auc": (r.get("pr_auc") or {}).get("delta_pr_auc"),
                    "direction": r.get("direction")})
    order = {t: i for i, t in enumerate(SECONDARY_THEMES)}
    return sorted(out, key=lambda x: order.get(x["theme"], len(order)))


def secondary_table(src: FinalSource) -> pd.DataFrame:
    rows = []
    for r in secondary_rows(src):
        rows.append({"question": r["theme"], "A − B": f"{r['A']} − {r['B']}", "notes": r["n_notes"] or "—",
                     "F2 A": num(r["f2_a"]), "F2 B": num(r["f2_b"]), "ΔF2 [95%]": delta_ci(r["delta"], "ci95"),
                     "ΔPR-AUC [95%]": delta_ci(r["pr_auc"], "ci95"),
                     "direction (95%)": DECISION_TEXT.get(r["direction"]) if r["available"] else
                     f"not available: {short_reason(r['reason'])}"})
    return pd.DataFrame(rows).set_index(["question", "A − B"])


def variant_table(src: FinalSource) -> pd.DataFrame:
    """The registered final-variant choice (amendment 2, 'tuning'): the real_dev PR-AUC of each candidate seed ensemble;
    the highest wins (ties: the earlier candidate, i.e. v1, then the simpler variant)."""
    record = (read_json(VARIANT_RECORD).get("choices") or {}) if (ROOT / VARIANT_RECORD).is_file() else {}
    rows = []
    for best, v in (src.fa.get("variant_choice") or {}).items():
        cands = list((v.get("candidates") or {}).items())
        model = src.systems[cands[0][0]].label if cands and cands[0][0] in src.systems else best
        for cand, c in cands:
            rows.append({"model": model, "candidate": src.systems[cand].label if cand in src.systems else cand,
                         "real_dev PR-AUC": num(c.get("pr_auc_real_dev"), 4) if c.get("pr_auc_real_dev") is not None else
                         f"— ({short_reason(c.get('reason'))})",
                         "chosen": "✓" if cand == v.get("chosen") else "",
                         "recorded before the freeze": "✓" if record.get(best) == cand else ""})
    return pd.DataFrame(rows).set_index(["model", "candidate"])


def teacher_table() -> pd.DataFrame:
    """Distillation D: the unlabelled pool and the teacher's pseudo-labels (text-free summaries)."""
    t, pm = read_json(TEACHER_SUMMARY), read_json(POOL_MANIFEST)
    te, ppn, c = t.get("teacher") or {}, t.get("positives_per_note") or {}, pm.get("counts") or {}
    jac = (pm.get("annotated_id_check") or {}).get("max_jaccard_kept_to_annotated")
    rows = [("pool", f"{c.get('kept_notes')} unlabelled MTSamples consult notes, {c.get('statements'):,} statements; none of "
                     f"the 80 annotated notes (largest word 5-gram Jaccard similarity to one of them: {jac})"),
            ("teacher", f"{te.get('model')}, {te.get('mode')}-shot, prompt {te.get('prompt_version')}, {te.get('decoding')}; "
                        f"system prompt identical to the registered zero-shot run: {te.get('system_prompt_equals_registered_run')}"),
            ("unparseable replies", f"{te.get('parse_failures')}"),
            ("pseudo-labels", f"{t.get('positives')} CRITICAL of {t.get('statements'):,} statements "
                              f"({100 * (t.get('positive_rate') or 0):.1f}%) in {t.get('notes')} notes; CRITICAL if the "
                              "teacher flagged the statement, else OTHER (no subtype)"),
            ("CRITICAL per note", f"mean {num(ppn.get('mean'), 2)}, median {ppn.get('median')}, max {ppn.get('max')}; "
                                  f"{ppn.get('notes_without_positive')} notes without any")]
    return pd.DataFrame(rows, columns=["item", "value"]).set_index("item")


def label_agreement_table(src: FinalSource) -> pd.DataFrame:
    """The registered secondary 'reference labels vs silver labels', per split."""
    rows = {}
    for sp, a in (src.fa.get("label_agreement") or {}).items():
        if isinstance(a, dict) and "n" in a:
            rows[sp] = {"statements": f"{a['n']:,}", "binary agreement": num(a["binary_agreement"]),
                        "κ binary": num(a["kappa_binary"]), "six-way agreement": num(a["six_way_agreement"]),
                        "κ six-way": num(a["kappa_six_way"]),
                        "CRITICAL: panel / silver": f"{a['n_critical_reference']} / {a['n_critical_silver']}"}
    return pd.DataFrame.from_dict(rows, orient="index")


# -------------------------------------------------------------------------------------------- 5 · error profile
def fp_per_note(src: FinalSource, systems: list[FinalSystem]) -> pd.DataFrame:
    """False alarms per note by reference type (rows: systems, main operating point, evaluation split)."""
    rows = {}
    for s in systems:
        m = src.op(s.name)
        rows[s.name] = {t: (m["fp_by_type"].get(t) or {}).get("fp", 0) / m["n_notes"] for t in LOOKALIKE_ORDER}
    return pd.DataFrame.from_dict(rows, orient="index")[list(LOOKALIKE_ORDER)]


def fp_share_table(src: FinalSource, systems: list[FinalSystem]) -> pd.DataFrame:
    """Per non-critical reference type and system: statements flagged CRITICAL / statements of the type, and the type's
    share of the system's false alarms."""
    cols = {}
    for s in systems:
        m = src.op(s.name)
        for t in LOOKALIKE_ORDER:
            v = m["fp_by_type"].get(t) or {}
            cols.setdefault((s.label, "flagged / statements"), {})[TYPE_NAMES[t]] = (
                f"{v.get('fp', 0)} / {v.get('n', 0)} ({100 * (v.get('rate') or 0):.1f}%)")
            cols.setdefault((s.label, "share of its false alarms"), {})[TYPE_NAMES[t]] = (
                f"{100 * v.get('fp', 0) / m['fp']:.0f}%" if m.get("fp") else "—")
    df = pd.DataFrame(cols)
    df.columns = pd.MultiIndex.from_tuples(df.columns)
    return df


def subtype_recall(src: FinalSource, systems: list[FinalSystem]) -> tuple[pd.DataFrame, dict]:
    """Recall by CRITICAL subtype (rows: systems) and the number of reference CRITICAL statements of each subtype."""
    rows, n = {}, {}
    for s in systems:
        rs = src.op(s.name).get("recall_by_subtype") or {}
        rows[s.name] = {k: v.get("recall") for k, v in rs.items()}
        for k, v in rs.items():
            n[k] = max(n.get(k, 0), v.get("n") or 0)
    cols = [k for k in SUBTYPES if n.get(k)] + sorted(k for k in n if k not in SUBTYPES and n[k])
    return pd.DataFrame.from_dict(rows, orient="index").reindex(columns=cols).astype(float), {k: n[k] for k in cols}


# -------------------------------------------------------------------------------------------- 6 · robustness and cost
def seed_rows(src: FinalSource) -> list[dict]:
    """The single seeds of the seed ensembles that the analysis reports per seed (exploratory)."""
    out = []
    for s in src.systems.values():
        if s.seed_of and s.available and src.op(s.name):
            seed = re.search(r"_s(\d+)$", s.name)
            out.append({"ensemble": s.seed_of, "seed": seed.group(1) if seed else s.name, "name": s.name,
                        "m": src.op(s.name), "pr_auc": src.pr_auc(s.name), "threshold": src.threshold(s.name)})
    return out


def seed_table(src: FinalSource) -> pd.DataFrame:
    rows, index = [], []
    by = collections.defaultdict(list)
    for r in seed_rows(src):
        by[r["ensemble"]].append(r)
    if not by:
        return pd.DataFrame()
    for e, seeds in by.items():
        for r in [*seeds, {"seed": "ensemble (registered)", "m": src.op(e), "pr_auc": src.pr_auc(e),
                           "threshold": src.threshold(e)}]:
            index.append((src.systems[e].label, r["seed"]))
            m = r["m"]
            rows.append({"threshold": r["threshold"], "F2 [95% CI]": est_ci(m), "recall": num(m["recall"]),
                         "precision": num(precision_of(m)), "FP / note": num(m["fp_per_note"], 2), "PR-AUC": num(r["pr_auc"])})
    return pd.DataFrame(rows, index=pd.MultiIndex.from_tuples(index, names=["seed ensemble", "seed"]))


def threshold_rows(src: FinalSource) -> list[dict]:
    """Every scored system, once per set of prediction folders (by_folders: the untrained twin and the single seeds
    included): its synthetic-dev and real-dev thresholds and the metrics each gives on the evaluation split; in the final
    analysis also the real_dev metrics at the real-dev threshold (in-sample)."""
    out = []
    for s in src.by_folders():
        syn = src.op(s.name, "synthetic") if s.scored else None
        if not syn:
            continue
        t = s.rec.get("thresholds") or {}
        real = (t.get("real_test_applied") if src.split == TEST else None) or t.get("real_dev")
        if real is None and t.get("real_dev_by_fold"):
            real = float(np.mean(list(t["real_dev_by_fold"].values())))
        out.append({"name": s.name, "label": s.label, "group": s.group, "t_syn": t.get("synthetic_dev"),
                    "t_real": src.threshold(s.name), "t_real_value": real, "syn": syn, "main": src.op(s.name),
                    "dev": src.op(s.name, split=DEV) if src.split != DEV else None})
    return out


def threshold_table(src: FinalSource) -> pd.DataFrame:
    rows, index = [], []
    for r in threshold_rows(src):
        index.append(r["label"])
        row = {("synthetic-dev threshold", "threshold"): f"{r['t_syn']:.3g}"}
        for key, head, thr in (("syn", "synthetic-dev threshold", None), ("main", "real-dev threshold", r["t_real"])):
            m = r[key]
            if thr is not None:
                row[(head, "threshold")] = thr
            row.update({(head, "F2"): num(m["f2"]), (head, "recall"): num(m["recall"]),
                        (head, "precision"): num(precision_of(m)), (head, "FP / note"): num(m["fp_per_note"], 2)})
        row[("", "ΔF2 (real-dev − synthetic-dev)")] = f"{r['main']['f2'] - r['syn']['f2']:+.3f}"
        if r["dev"]:
            row[("real_dev, real-dev threshold (in-sample)", "F2")] = num(r["dev"]["f2"])
        rows.append(row)
    df = pd.DataFrame(rows, index=pd.Index(index, name="system"))
    df.columns = pd.MultiIndex.from_tuples(df.columns)
    return df


def dev_test_gaps(src: FinalSource) -> dict[str, float]:
    """In the final analysis: the in-sample real_dev F2 minus the evaluation-split F2 of every system of by_folders(), the
    prompted LLMs (no threshold) included; empty in the dry run, which has no evaluation split other than real_dev."""
    if src.split == DEV:
        return {}
    out = {}
    for s in src.by_folders():
        dev = src.op(s.name, split=DEV)
        if dev and dev.get("f2") is not None:
            out[s.name] = dev["f2"] - src.op(s.name)["f2"]
    return out


def latency_table(src: FinalSource) -> pd.DataFrame | None:
    """Latency and memory of the registered final systems (consulttrace.eval.latency; local hardware, no API cost), with
    the F2 of the same system on the evaluation split; None while results/final/latency.json does not exist."""
    rows = src.ff.latency_rows(src.inp)
    if not rows:
        return None
    out = [{"system": r["label"], "device, precision": f"{r.get('device') or '—'}, {r.get('precision') or '—'}",
            "load (s)": num(r.get("load_s"), 1), "seconds / note": num(r.get("s_per_note"), 2),
            "statements / s": num(r.get("stmt_per_s"), 1), "peak memory (GiB)": num(r.get("peak_gib"), 2),
            "weights on disk (GiB)": num(r.get("disk_gib"), 2), f"F2 ({src.split})": num(r.get("f2"))} for r in rows]
    return pd.DataFrame(out).set_index("system")


# -------------------------------------------------------------------------------------------- 7 · improvement cycles
def panel_table() -> pd.DataFrame:
    """The AI judge panel in each labelling phase (consulttrace.panel.stats): agreement in the blind first round, how the
    final labels were reached, and agreement with the phase's reference (synthetic: labels by construction; real notes:
    silver labels, an earlier LLM annotation, not a gold standard)."""
    cols = {}
    for phase, rel in PANEL_STATS.items():
        if not (ROOT / rel).is_file():
            continue
        s = read_json(rel)
        r0, res, dl = s.get("round0") or {}, s.get("resolution") or {}, s.get("deliberation") or {}
        ref = (s.get("reference") or {}).get("final") or {}
        crit, rounds, fb = ref.get("critical") or {}, res.get("resolved_by_consensus_per_round") or {}, res.get("fallback") or {}
        ref_name = "labels by construction" if phase.startswith("synthetic") else "silver labels"
        cols[phase] = {
            "notes / statements": f"{s.get('n_notes')} / {s.get('n_statements'):,}",
            "round 0: Fleiss κ, six types / CRITICAL vs not": f"{num(r0.get('fleiss_kappa_6way'))} / "
                                                             f"{num(r0.get('fleiss_kappa_binary'))}",
            "round 0: all five judges agree, six types / CRITICAL vs not":
                f"{100 * (r0.get('unanimous_6way') or {}).get('rate', 0):.1f}% / "
                f"{100 * (r0.get('unanimous_binary') or {}).get('rate', 0):.1f}%",
            "disputed after round 0 (statements)": f"{res.get('disputed_after_round0') or 0:,}",
            "consensus reached in deliberation round 1 / 2 / 3": " / ".join(f"{rounds.get(k, 0):,}" for k in ("1", "2", "3")),
            "majority-vote fallback (incl. tie-break)": f"{(fb.get('majority') or 0) + (fb.get('majority_tiebreak') or 0):,}",
            "final label ≠ round-0 majority (of which CRITICAL vs not)": f"{dl.get('changed_by_deliberation') or 0:,} "
                                                                        f"({dl.get('binary_changed') or 0:,})",
            "reference compared with": ref_name,
            "CRITICAL vs the reference: recall / precision": f"{num(crit.get('recall'))} / {num(crit.get('precision'))}",
            "CRITICAL statements: reference / panel": f"{crit.get('reference_critical')} / {crit.get('panel_critical')}",
            "six types vs the reference: agreement (κ)": f"{num(ref.get('accuracy_6way'))} ({num(ref.get('kappa_6way'))})"}
    return pd.DataFrame(cols)


V2_FORMAT = {"C1": "pct", "C2": "pct", "C3": "ratio", "C4": "words", "C5": "auc", "C6": "pct"}


def _v2(cid: str, x) -> str:
    if x is None:
        return "—"
    kind = V2_FORMAT.get(cid)
    return (f"{100 * x:.1f}%" if kind == "pct" else f"{x:.0f}" if kind == "words" else f"{x:.3f}" if kind == "auc" else
            f"{x:.2f}")


def v2_table(src: FinalSource) -> pd.DataFrame:
    """The six registered data-v2 acceptance criteria: threshold, v1 value, real reference and each pilot's v2 value
    (✓ pass / ✗ fail). C5 compares v1 and v2 at the pilot's size, so its v1 value is given per pilot."""
    acc = read_json(V2_ACCEPTANCE)
    real = {k: v.get("real") for k, v in (src.ff.v2_values(src.inp) or {}).items()}
    rows = {}
    for c in acc.get("criteria") or []:
        cid = c["id"]
        row = {"criterion": c.get("criterion"), "v1 (train + dev)": "per pilot" if cid == "C5" else _v2(cid, c.get("v1")),
               "real reference": _v2(cid, real.get(cid))}
        for p in src.inp.v2_pilots():
            pc = p["criteria"].get(cid) or {}
            val = _v2(cid, pc.get("v2"))
            if cid == "C5" and pc.get("v1") is not None and pc.get("v2") is not None:
                val += f" vs v1 {_v2(cid, pc['v1'])} (drop {pc['v1'] - pc['v2']:+.3f})"
            mark = "✓" if pc.get("pass") else "✗" if pc.get("pass") is False else ""
            row[f"pilot {p['pilot']} (prompt {p.get('prompt') or '?'})"] = f"{val} {mark}".strip()
        rows[cid] = row
    planned = {}
    for h in acc.get("pilot_history") or []:
        st = (read_json(h["file"]).get("v2_status") if h.get("file") and (ROOT / h["file"]).is_file() else None) or {}
        planned[h.get("pilot")] = st.get("planned") if isinstance(st, dict) else None
    rows["notes"] = {"criterion": "notes: v2 generated / kept of the planned train + dev notes",
                     "v1 (train + dev)": f"{((acc.get('values') or {}).get('v1') or {}).get('n_notes', '—')} kept",
                     "real reference": "—"}
    for p in src.inp.v2_pilots():
        rows["notes"][f"pilot {p['pilot']} (prompt {p.get('prompt') or '?'})"] = (
            f"{p.get('generated', '—')} / {p.get('kept', '—')}"
            + (f" of {planned[p['pilot']]:,}" if planned.get(p["pilot"]) else ""))
    return pd.DataFrame.from_dict(rows, orient="index")


def invariance_table() -> pd.DataFrame:
    """The batch-invariance check behind registered bug fix 1: the same real_dev statements scored by the seed-13 LoRA
    adapter in batches of 16 and one by one, in bfloat16 (the midterm scoring) and in float32 with TF32 off (the fix)."""
    rows = {}
    for dtype, rel in INVARIANCE_LOGS.items():
        if not (ROOT / rel).is_file():
            continue
        d = read_json(rel)
        b, t, st = d.get("batch_16_vs_1") or {}, d.get("seconds_per_100_statements") or {}, d.get("statements") or {}
        name = "bfloat16 (midterm scoring)" if dtype == "bfloat16" else "float32, TF32 off (the fix)"
        rows[name] = {"statements (notes)": f"{st.get('n')} ({st.get('notes')} {st.get('split')} notes)",
                      "parameter dtypes": ", ".join(f"{k} {v}" for k, v in (d.get("param_dtypes_at_scoring") or {}).items())
                      or "—",
                      "max |Δp|, batch 16 vs 1": f"{b.get('max_abs_dp'):.3g}", "mean |Δp|": f"{b.get('mean_abs_dp'):.3g}",
                      "99th pct |Δp|": f"{b.get('p99_abs_dp'):.3g}", "identical scores": b.get("n_identical"),
                      "seconds / 100 statements (batch 16 / 1)": f"{t.get('batch_16'):.2f} / {t.get('batch_1'):.2f}"}
    return pd.DataFrame.from_dict(rows, orient="index")


def stage2_table(src: FinalSource) -> pd.DataFrame | None:
    """Stage 2 (exploratory) on the synthetic test-split letters: omission recall, precision, F2 and false alarms per
    letter of each detector, with the gold recommendation list and end to end with Stage 1's list."""
    rows = src.ff.stage2_rows(src.inp)
    if not rows:
        return None
    out = []
    for r in rows:
        m = r["m"]
        ci = m.get("ci95") or {}
        out.append({"detector": r["detector_name"], "recommendation list": r["setting_name"],
                    "recall [95% CI]": f"{num(m.get('recall'), 2)} {ci_text(ci.get('recall'))}",
                    "precision": num(m.get("precision"), 2), "F2": num(m.get("f2"), 2),
                    "false alarms / letter [95% CI]": f"{num(m.get('fa_per_letter'), 2)} {ci_text(ci.get('fa_per_letter'))}"})
    return pd.DataFrame(out).set_index(["detector", "recommendation list"])
