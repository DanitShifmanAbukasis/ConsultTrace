"""Generated result blocks of the final README: every number between the marker comments

    <!-- results:NAME:start -->   ...   <!-- results:NAME:end -->

is written by this module from a result file, so that the README, the slides and the result files cannot disagree (course
rule: "the numbers in the README, the slides and the result files must match"). Nothing is recomputed: every value is
read from a file the pipeline wrote and only formatted, at the precision of the analysis' own tables
(results/final/**/tables/*.csv, summary.md: metrics 3 decimals, false alarms per note 2). No real_test prediction or label
file is ever opened (test lock, consulttrace.eval.test_lock): real_test numbers can only come from the registered final
analysis, results/final/final_analysis.json.

Blocks and sources (paths relative to --root, default: the repository):
  at_a_glance    3-5 headline bullets                        --analysis (default results/final/final_analysis.json)
  datasets       splits, real-note selection, unlabelled pool data/processed/dataset_summary.json,
                                                             data/real/mtsamples_stats.json, data/processed/real80_notes_meta.jsonl,
                                                             data/real/distill/pool_manifest.json
  generation     synthetic v1: planned -> kept, filter reasons data/synthetic/v1/{plan_summary,finalize_summary}.json
  examples       scenario -> sentence -> model output; errors  data/synthetic/v1/scenarios.jsonl, data/processed/synthetic_statements.jsonl,
                                                             results/predictions/{bioclinicalbert,qwen2.5-1.5b_lora_fp32_s13}/
                                                             (synthetic dev only: public text)
  main_table     every system on the evaluation split        --analysis (+ results/final/latency.json: seconds per note)
  primaries      P1-P3, reported-next-to-it, sensitivity     --analysis
  secondary      secondary comparisons, variant choice,      --analysis
                 reference-vs-silver agreement
  error_profile  false alarms by look-alike type, recall by  --analysis
                 CRITICAL subtype
  panel          AI judge panel: synthetic validation,       data/synthetic/panel_validation/final/stats.json,
                 real_dev, real_test; deliberation example   data/real/panel/{dev,test}/final/stats.json,
                                                             results/final/showcase/panel_deliberation_showcase.json
  v2             data-v2 acceptance criteria, pilot history  data/synthetic/v2_pilot1/acceptance_pilot.json (pilot 1),
                                                             data/synthetic/v2/acceptance_pilot.json (pilot 2),
                                                             data/synthetic/v2/acceptance.json (full v2; v1 at full size)
  scoring_fix    LoRA scoring: bf16 vs float32 batch effect  results/experiment_logs/invariance_{bf16,fp32}.json
  stage2         Stage 2 key findings and test table         results/stage2/stage2_summary.md (copied) + stage2_results.json
  latency        latency and cost                            results/final/latency.json
A missing source makes its block say "Pending — produced by `<command>`" instead of showing numbers. An analysis whose
`mode` is not "final" (the dev dry run) opens every block built from it with a DEV DRY RUN banner and labels its bullets,
tables and captions "DEV DRY RUN" (in-sample on the 20 real_dev notes: not the final result).

The ★ (best F2) and "our best" marks follow the final deck (consulttrace.report.final_figures: highest F2 among the
headline systems MAIN_SET; a final variant that is the v1 system itself is not repeated); the baseline is
configs/final_analysis.yaml -> secondary.comparator.

Usage (from the repository root):
  PYTHONPATH=src .venv/bin/python -m consulttrace.report.final_readme                 # the final analysis (or "pending")
  PYTHONPATH=src .venv/bin/python -m consulttrace.report.final_readme --analysis results/final/dev_dry_run/final_analysis.json
  PYTHONPATH=src .venv/bin/python -m consulttrace.report.final_readme --check [--analysis ...]   # README up to date?
  PYTHONPATH=src .venv/bin/python -m consulttrace.report.final_readme --print main_table [--analysis ...]
Exit codes: 0 written / up to date; 1 (--check) a block differs from what would be generated, or a block is missing from
the README; 2 malformed, duplicated or unknown markers. --check never writes.
"""
from __future__ import annotations

import argparse
import collections
import difflib
import json
import re
import sys
from dataclasses import dataclass, field
from pathlib import Path

from consulttrace.report import final_figures as F

ROOT = Path(__file__).resolve().parents[3]
README = "README.md"
ANALYSIS_FINAL = "results/final/final_analysis.json"
ANALYSIS_DRY = "results/final/dev_dry_run/final_analysis.json"
SRC = {
    "dataset": "data/processed/dataset_summary.json",
    "mtsamples": "data/real/mtsamples_stats.json",
    "real_meta": "data/processed/real80_notes_meta.jsonl",
    "pool": "data/real/distill/pool_manifest.json",
    "plan_v1": "data/synthetic/v1/plan_summary.json",
    "finalize_v1": "data/synthetic/v1/finalize_summary.json",
    "scenarios_v1": "data/synthetic/v1/scenarios.jsonl",
    "statements": "data/processed/synthetic_statements.jsonl",
    "panel_syn": "data/synthetic/panel_validation/final/stats.json",
    "panel_dev": "data/real/panel/dev/final/stats.json",
    "panel_test": "data/real/panel/test/final/stats.json",
    "showcase": "results/final/showcase/panel_deliberation_showcase.json",
    "dev_cases": "results/final/examples/dev_cases.json",
    "v2_pilot1": "data/synthetic/v2_pilot1/acceptance_pilot.json",
    "v2_pilot2": "data/synthetic/v2/acceptance_pilot.json",
    "v2_full": "data/synthetic/v2/acceptance.json",
    "inv_bf16": "results/experiment_logs/invariance_bf16.json",
    "inv_fp32": "results/experiment_logs/invariance_fp32.json",
    "stage2_md": "results/stage2/stage2_summary.md",
    "stage2_json": "results/stage2/stage2_results.json",
    "latency": "results/final/latency.json",
    "config": "configs/final_analysis.yaml",
    "prereg": "logs/preregistration.log",
}
PY = "PYTHONPATH=src .venv/bin/python"
CMD = {
    "final": f"{PY} -m consulttrace.eval.final_analysis",
    "dry": f"{PY} -m consulttrace.eval.final_analysis --dev-dry-run",
    "dataset": f"{PY} -m consulttrace.data.build",
    "mtsamples": f"{PY} -m consulttrace.real.mtsamples build",
    "real_meta": f"{PY} -m consulttrace.real.text_free",
    "pool": f"{PY} -m consulttrace.distill.pool",
    "generation": "bash scripts/generate_v1.sh && bash scripts/audit_and_finalize_v1.sh",
    "predictions": f"{PY} -m consulttrace.models.bert_classifier --name bioclinicalbert --seed 13 / "
                   f"{PY} -m consulttrace.models.lora_qwen --name qwen2.5-1.5b_lora_fp32_s13 --adapter-from qwen2.5-1.5b_lora --seed 13",
    "panel": f"{PY} -m consulttrace.panel.stats --phase {{phase}}",
    "v2_pilot": "bash scripts/generate_v2.sh pilot 96 && bash scripts/audit_and_finalize_v2.sh pilot",
    "v2_full": "bash scripts/generate_v2.sh full && bash scripts/audit_and_finalize_v2.sh full",
    "invariance": f"{PY} -m consulttrace.models.lora_qwen --name invariance_{{d}} --adapter-from qwen2.5-1.5b_lora "
                  f"--invariance-check 200 --seed 13 --score-dtype {{dtype}}",
    "stage2": f"{PY} -m consulttrace.stage2.run",
    "latency": f"{PY} -m consulttrace.eval.latency --notes real_dev --systems bioclinicalbert bioclinicalbert_ens "
               "qwen2.5-1.5b_lora qwen2.5-1.5b_lora_ens qwen2.5-1.5b_yesno_zero llm_llama70b_zero llm_gptoss120b_zero "
               "llm_llama70b_realdevshot --shot-labels data/processed/real_statements_panel_dev.jsonl",
}
BLOCKS = ("at_a_glance", "datasets", "generation", "examples", "dev_cases", "main_table", "primaries", "secondary", "error_profile",
          "panel", "v2", "scoring_fix", "stage2", "latency")
MARK = re.compile(r"<!--\s*results:([A-Za-z0-9_]+):(start|end)\s*-->")

LOOKALIKES = ("INPATIENT_PLAN", "OTHER", "HISTORY", "DONE_INPATIENT", "RULED_OUT")
TYPE_NAME = {"CRITICAL": "critical", "HISTORY": "history", "RULED_OUT": "ruled out", "DONE_INPATIENT": "done in hospital",
             "INPATIENT_PLAN": "in-hospital plan", "OTHER": "other"}
SUBTYPES = ("MED_START", "MED_CHANGE", "FOLLOW_UP_TEST", "FOLLOW_UP_VISIT", "MONITORING", "RESTRICTION")
SUBTYPE_NAME = {"MED_START": "new drug", "MED_CHANGE": "drug change", "FOLLOW_UP_TEST": "follow-up test",
                "FOLLOW_UP_VISIT": "follow-up visit", "MONITORING": "monitoring", "RESTRICTION": "restriction"}
SPLIT_NAME = {"train": "Synthetic train", "dev": "Synthetic dev", "test_id": "Synthetic test: unseen archetypes",
              "test_ood_generator": "Synthetic test: held-out writer model (Qwen3.6)",
              "test_ood_specialty": "Synthetic test: held-out specialties (infectious disease, psychiatry)"}
SPLIT_USE = {"train": "training", "dev": "checkpoint selection; synthetic-dev thresholds (reported next to the main ones)",
             "test_id": "synthetic test", "test_ood_generator": "synthetic test (generator shift)",
             "test_ood_specialty": "synthetic test (specialty shift)"}
ROLE = {"lora": "trained on our synthetic notes (P1)", "bert": "trained on our synthetic notes (P2)",
        "lora_twin": "control: the same Qwen, untrained (P1)", "llama": "prompted LLM (P2)",
        "gptoss": "prompted LLM", "llama_realdev_shot": "prompted LLM + 2 real_dev notes as worked examples",
        "lora_best": "final tuned variant", "bert_best": "final tuned variant",
        "lora_S": "+ real_dev notes, cross-fitted (S)", "bert_S": "+ real_dev notes, cross-fitted (S)",
        "lora_T1": "tuning candidate", "lora_T2": "tuning candidate", "bert_T1": "tuning candidate",
        "bert_T2": "tuning candidate", "lora_v2": "data-v2 candidate", "bert_v2": "data-v2 candidate",
        "lora_lookalikes_with": "look-alike ablation (P3)", "lora_lookalikes_without": "look-alike ablation (P3)",
        "bert_lookalikes_with": "look-alike ablation (P3)", "bert_lookalikes_without": "look-alike ablation (P3)",
        "lora_R0": "relabelling ablation R", "lora_R1": "relabelling ablation R", "lora_R2": "relabelling ablation R",
        "bert_R0": "relabelling ablation R", "bert_R1": "relabelling ablation R", "bert_R2": "relabelling ablation R",
        "lora_D": "+ Llama-labelled unlabelled real consults (D)", "bert_D": "+ Llama-labelled unlabelled real consults (D)"}
EXTRA_SHORT = {"bert_D": "BERT-D", "lora_D": "LoRA-D", "bert_S": "BERT-S (cross-fit)", "lora_S": "LoRA-S (cross-fit)",
               "bert_lookalikes_with": "BERT L-with", "bert_lookalikes_without": "BERT L-without",
               "lora_lookalikes_with": "LoRA L-with", "lora_lookalikes_without": "LoRA L-without",
               "bert_s13": "BERT seed 13", "bert_s14": "BERT seed 14",
               "bert_s15": "BERT seed 15", "lora_s13": "LoRA seed 13", "lora_s14": "LoRA seed 14", "lora_s15": "LoRA seed 15"}
DECISION_NAME = {"lora_lookalikes_with": "with look-alikes", "lora_lookalikes_without": "without look-alikes",
                 "bert_lookalikes_with": "with look-alikes", "bert_lookalikes_without": "without look-alikes"}
QUESTION = {"P1": "Does training on our synthetic notes help the same small model?",
            "P2": "Does a small trained model beat an off-the-shelf 70B LLM?",
            "P3": "Do look-alikes in the training data help (size- and prior-matched arms)?"}
DECISION = {"a_better": "{a} better", "b_better": "{b} better",
            "no_significant_difference": "no significant difference detected"}
SENS_ROWS = (("labels:silver", "thresholds_rechosen", "silver labels, thresholds re-chosen"),
             ("labels:silver", "thresholds_fixed", "silver labels, main thresholds kept"),
             ("labels:panel_r0maj", "thresholds_rechosen", "panel round-0 majority (no deliberation), thresholds re-chosen"),
             ("labels:panel_r0maj", "thresholds_fixed", "panel round-0 majority, main thresholds kept"),
             ("unanimous_r0", None, "only statements with a unanimous round-0 panel vote"),
             ("d25:without_a1_decided", None, "D25: without labels decided by rule A1"),
             ("d25:both_annotators_critical", None, "D25: positives both blind annotators called CRITICAL"),
             ("d25:adjudication_decided_positives", None, "D25: positives decided by adjudication"),
             ("d25:screened_yes_notes", None, "D25: notes screened 'yes' only"),
             ("d25:without_uncertain", None, "D25: without silver-uncertain statements"))
# Concrete examples (synthetic dev: public text). One note shown item by item (scenario -> sentence -> scores), then errors
# of the two trained models with our reading of the likely cause (a hypothesis, not a tested cause).
EXAMPLE_NOTE = "syn-neurology-00252"
EXAMPLE_ITEMS = ("c4", "d1", "c1", "c3", "d4", "d5", "c2")
EXAMPLE_SYSTEMS = (("bioclinicalbert", "BERT (seed 13)"), ("qwen2.5-1.5b_lora_fp32_s13", "LoRA-Qwen (seed 13, float32)"))
ERROR_EXAMPLES = (
    ("syn-neurology-00252#55", "An imperative drug restriction ('no heparin until …') reads like a post-discharge "
                               "restriction; its in-hospital scope (DVT prophylaxis during the stay) is only implicit"),
    ("syn-hematology_oncology-00280#19", "The generator dropped the past tense of a history item and placed it under "
                                         "RECOMMENDATIONS: as written it reads like a plan (generation noise in the label, "
                                         "not only a model error)"),
    ("syn-cardiology-00026#32", "Rule A1 (a drug started in hospital that continues at home is CRITICAL) against an "
                                "in-hospital timing word ('tomorrow morning'): BERT follows the timing cue"),
    ("syn-hematology_oncology-00095#37", "A verbless lab list without a timing word; BERT keys on action verbs, the LoRA "
                                         "model reads the clinic context ('at the oncology visit')"),
    ("syn-cardiology-00026#30", "A 'status-post' line under ASSESSMENT AND PLAN; BERT's very low synthetic-dev cut-off "
                                "lets weak scores through, the LoRA model does not flag it"),
)


# ------------------------------------------------------------------------------------------------------------- markers
class MarkerError(ValueError):
    """Malformed, nested, duplicated or unknown block markers."""


def parse_blocks(text: str) -> dict[str, tuple[int, int]]:
    """{block name: (start, end) of its content} for every marker pair of `text`, in any order."""
    spans: dict[str, tuple[int, int]] = {}
    open_name, open_pos, open_line = None, 0, 0
    for m in MARK.finditer(text):
        name, kind = m.group(1), m.group(2)
        line = text.count("\n", 0, m.start()) + 1
        if kind == "start":
            if open_name is not None:
                raise MarkerError(f"line {line}: block {name!r} starts inside block {open_name!r} (line {open_line})")
            if name in spans:
                raise MarkerError(f"line {line}: block {name!r} appears twice")
            open_name, open_pos, open_line = name, m.end(), line
        else:
            if open_name != name:
                raise MarkerError(f"line {line}: end marker of {name!r} without its start marker"
                                  + (f" (open block: {open_name!r}, line {open_line})" if open_name else ""))
            spans[name] = (open_pos, m.start())
            open_name = None
    if open_name is not None:
        raise MarkerError(f"line {open_line}: block {open_name!r} has no end marker")
    return spans


def content(body: str) -> str:
    """What goes between the two markers: the block text with one newline on each side."""
    return "\n" + body.strip("\n") + "\n"


def update(text: str, generated: dict[str, str]) -> tuple[str, list[str], list[str]]:
    """Replace the content of every block of `text` -> (new text, names of the blocks that changed, generated blocks that
    have no markers in `text`). Raises MarkerError on bad or unknown markers (nothing is replaced then)."""
    spans = parse_blocks(text)
    unknown = sorted(set(spans) - set(generated))
    if unknown:
        raise MarkerError(f"unknown block(s) {unknown}; known: {sorted(generated)}")
    out, pos, changed = [], 0, []
    for name, (a, b) in sorted(spans.items(), key=lambda kv: kv[1][0]):
        new = content(generated[name])
        if text[a:b] != new:
            changed.append(name)
        out += [text[pos:a], new]
        pos = b
    out.append(text[pos:])
    return "".join(out), changed, [n for n in generated if n not in spans]


# ------------------------------------------------------------------------------------------------------------- sources
def _json(p: Path):
    try:
        return json.loads(p.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None


def _jsonl(p: Path):
    try:
        return [json.loads(line) for line in p.read_text(encoding="utf-8").splitlines() if line.strip()]
    except (OSError, ValueError):
        return None


def _text(p: Path):
    try:
        return p.read_text(encoding="utf-8")
    except OSError:
        return None


def rel(path, root: Path) -> str:
    """`path` relative to `root` when inside it (the form shown in the README), else as given."""
    p = Path(path)
    q = p if p.is_absolute() else root / p
    try:
        return q.resolve().relative_to(root.resolve()).as_posix()
    except ValueError:
        return str(path)


@dataclass
class Sources:
    """Every input of the README blocks (None = file missing). Build with Sources.load(); tests build it directly."""
    root: Path = ROOT
    analysis_rel: str = ANALYSIS_FINAL
    fa: dict | None = None
    dataset: dict | None = None
    mtsamples: dict | None = None
    real_meta: list | None = None
    pool: dict | None = None
    plan_v1: dict | None = None
    finalize_v1: dict | None = None
    examples: dict | None = None          # {"scenario", "statements" {id: row}, "preds" {system: {id: row}}, "thresholds"}
    panel: dict = field(default_factory=dict)      # syn / dev / test -> stats.json
    showcase: dict | None = None
    dev_cases: list | None = None         # results/final/examples/dev_cases.json (report.final_examples)
    v2: dict = field(default_factory=dict)         # pilot1 / pilot2 / full -> acceptance JSON
    invariance: dict = field(default_factory=dict)  # bf16 / fp32 -> experiment log
    stage2_md: str | None = None
    stage2: dict | None = None
    latency: dict | None = None
    comparator: str = "llama"
    prereg: str | None = None
    dry_run_exists: bool = False

    @classmethod
    def load(cls, root=ROOT, analysis: str | None = None) -> "Sources":
        root = Path(root).resolve()
        a = analysis or ANALYSIS_FINAL
        ap = Path(a) if Path(a).is_absolute() else root / a
        g = {k: root / v for k, v in SRC.items()}
        cfg = {}
        try:
            import yaml
            cfg = yaml.safe_load(g["config"].read_text(encoding="utf-8")) or {}
        except Exception:  # missing or unreadable configuration: the default comparator
            cfg = {}
        return cls(root=root, analysis_rel=rel(ap, root), fa=_json(ap), dataset=_json(g["dataset"]),
                   mtsamples=_json(g["mtsamples"]), real_meta=_jsonl(g["real_meta"]), pool=_json(g["pool"]),
                   plan_v1=_json(g["plan_v1"]), finalize_v1=_json(g["finalize_v1"]), examples=load_examples(root),
                   panel={k: _json(g[f"panel_{k}"]) for k in ("syn", "dev", "test")}, showcase=_json(g["showcase"]), dev_cases=_json(g["dev_cases"]),
                   v2={k: _json(g[f"v2_{k}"]) for k in ("pilot1", "pilot2", "full")},
                   invariance={k: _json(g[f"inv_{k}"]) for k in ("bf16", "fp32")}, stage2_md=_text(g["stage2_md"]),
                   stage2=_json(g["stage2_json"]), latency=_json(g["latency"]),
                   comparator=((cfg.get("secondary") or {}).get("comparator")) or "llama", prereg=_text(g["prereg"]),
                   dry_run_exists=(root / ANALYSIS_DRY).exists())


def load_examples(root: Path) -> dict | None:
    """The synthetic-dev rows of the example note and of the error examples, their scenario, and the two systems' stored
    scores, decisions and synthetic-dev thresholds (public files only; nothing of a real note is read)."""
    ids = {sid for sid, _ in ERROR_EXAMPLES}
    notes = {EXAMPLE_NOTE} | {sid.split("#")[0] for sid, _ in ERROR_EXAMPLES}
    rows = {}
    try:
        with (root / SRC["statements"]).open(encoding="utf-8") as fh:
            for line in fh:
                if '"split": "dev"' not in line or not any(f'"note_id": "{n}"' in line for n in notes):
                    continue
                r = json.loads(line)
                if r.get("split") == "dev" and (r["note_id"] == EXAMPLE_NOTE or r["statement_id"] in ids):
                    rows[r["statement_id"]] = r
        scen = next((json.loads(line) for line in (root / SRC["scenarios_v1"]).open(encoding="utf-8")
                     if f'"scenario_id": "{EXAMPLE_NOTE}"' in line), None)
        preds, thr = {}, {}
        for name, _ in EXAMPLE_SYSTEMS:
            d = root / "results" / "predictions" / name
            preds[name] = {r["statement_id"]: r for r in _jsonl(d / "dev.jsonl") or [] if r["statement_id"] in rows}
            thr[name] = (_json(d / "config.json") or {}).get("threshold_synthetic_dev")
    except (OSError, ValueError, KeyError):
        return None
    if not rows or not scen or not all(preds.values()):
        return None
    return {"scenario": scen, "statements": rows, "preds": preds, "thresholds": thr}


# ---------------------------------------------------------------------------------------------------------- formatting
def f3(x) -> str:
    return "—" if x is None else f"{x:.3f}"


def s3(x) -> str:
    return "—" if x is None else f"{x:+.3f}"


def f2_(x) -> str:
    return "—" if x is None else f"{x:.2f}"


def pct(x, d: int = 1) -> str:
    return "—" if x is None else f"{100 * x:.{d}f}%"


def num(x) -> str:
    return "—" if x is None else (f"{x:,}" if isinstance(x, int) else f"{x:,.0f}")


def ci(c, signed: bool = False) -> str:
    if not c or len(c) != 2 or None in c:
        return ""
    f = s3 if signed else f3
    return f"[{f(c[0])}, {f(c[1])}]"


def g3(x) -> str:
    return "—" if x is None else f"{x:.3g}"


def score(x) -> str:
    """A model score: 4 decimals from 0.01 up (0.9998 stays distinguishable from 1), else scientific notation."""
    return "—" if x is None else (f"{x:.4f}" if x >= 0.01 else f"{x:.2e}")


def esc(s) -> str:
    return str(s).replace("|", "\\|").replace("\n", " ")


def link(path: str) -> str:
    return f"[`{path}`]({path})"


def pending(what: str, cmd: str, extra: str = "") -> str:
    return f"*Pending — {what}: produced by `{cmd}`.{(' ' + extra) if extra else ''}*"


def level_pct(level) -> str:
    return f"{100 * level:.2f}%" if level else "98.33%"


# ------------------------------------------------------------------------------------------------- analysis accessors
class A:
    """Read-only view of a final_analysis.json (schema 1); every accessor tolerates missing keys."""

    def __init__(self, S: Sources):
        self.S, self.fa = S, S.fa or {}
        self.dry = self.fa.get("mode") != "final"
        self.split = self.fa.get("evaluation_split") or ("real_dev" if self.dry else "real_test")
        self.systems = self.fa.get("systems") or {}

    @property
    def tag(self) -> str:
        return "DEV DRY RUN" if self.dry else "FINAL"

    def label_set(self) -> dict:
        labels = (self.fa.get("inputs") or {}).get("labels") or {}
        return labels.get("dev" if self.split == "real_dev" else "test") or {}

    def counts(self) -> tuple:
        s = (self.label_set().get("splits") or {}).get(self.split) or {}
        return s.get("n_notes"), s.get("n_statements"), s.get("n_critical")

    def banner(self) -> str:
        n_notes, n_st, n_cr = self.counts()
        src = f"Source: {link(self.S.analysis_rel)} (created {self.fa.get('created', '?')})"
        lab = self.label_set().get("set") or "?"
        if self.dry:
            return (f"> **DEV DRY RUN — not the final result.** Every number in this block is in-sample on the "
                    f"{num(n_notes)} real_dev notes ({num(n_st)} statements, {num(n_cr)} CRITICAL by the `{lab}` labels): "
                    f"thresholds and choices were made on the same notes, which flatters every thresholded system. No "
                    f"real_test file or label was read. {src}; the final numbers replace these after the registered final "
                    f"analysis (`{CMD['final']}`).")
        return (f"> **Registered final analysis** on the {num(n_notes)} real_test notes ({num(n_st)} statements, "
                f"{num(n_cr)} CRITICAL by the `{lab}` labels); every threshold and choice was made on the 20 real_dev notes. "
                f"{src}.")

    def where(self) -> str:
        n_notes, _, _ = self.counts()
        return f"{self.split} ({num(n_notes)} notes{', in-sample' if self.dry else ''})"

    def sysd(self, name) -> dict:
        return self.systems.get(name) or {}

    def available(self, name) -> bool:
        return bool(self.sysd(name).get("available"))

    def metrics(self, name) -> dict:
        return ((self.sysd(name).get("metrics") or {}).get(self.split)) or {}

    def op(self, name, which: str = "main") -> dict | None:
        ops = self.metrics(name).get("operating_points") or {}
        if which == "synthetic":
            return ops.get("synthetic_dev_threshold")
        return ops.get("real_dev_threshold") or ops.get("answers")

    def pr_auc(self, name):
        return self.metrics(name).get("pr_auc")

    def chosen(self, name):
        return ((self.fa.get("variant_choice") or {}).get(name) or {}).get("chosen")

    def label(self, name) -> str:
        # the registered configuration spells the model "gpt-oss-120B" and refers to systems by their keys
        # ("(= bert_T1)"); the README uses the model's own name and the systems' display names
        lab = (self.sysd(name).get("label") or (F.DISPLAY.get(name) or (name,))[0]).replace("gpt-oss-120B", "gpt-oss-120b")
        return re.sub(r"\(= (\w+)\)", lambda m: f"(= {(F.DISPLAY.get(m.group(1)) or (None, m.group(1)))[1]})", lab)

    def short(self, name) -> str:
        base = (F.DISPLAY.get(name) or (None, None))[1] or EXTRA_SHORT.get(name) or self.label(name)
        ch = self.chosen(name)
        return f"{base} ({F.VARIANT_TAG.get(ch, ch)})" if ch else base

    def family(self, name) -> str:
        s = self.sysd(name)
        if s.get("kind") == "pred_only":
            return "prompted"
        if name == "lora_twin":
            return "control"
        return "trained" if name in ("lora", "bert", "lora_best", "bert_best") else "variant"

    def key(self, name):
        s = self.sysd(name)
        return (s.get("kind"), tuple(sorted(s.get("prediction_dirs") or [])), tuple(sorted(s.get("excluded_dev_notes") or [])))

    def headline(self) -> list[str]:
        """The deck's headline systems (final_figures.MAIN_SET) that are available, without a final variant equal to v1."""
        out = []
        for n in F.MAIN_SET:
            if n.endswith("_best") and self.chosen(n) in ("lora", "bert"):
                continue
            m = self.op(n)
            if self.available(n) and m and m.get("f2") is not None:
                out.append(n)
        return out

    def best(self) -> str | None:
        rows = self.headline()
        return max(rows, key=lambda n: self.op(n)["f2"]) if rows else None

    def ours(self) -> str | None:
        rows = sorted(self.headline(), key=lambda n: -self.op(n)["f2"])
        return next((n for n in rows if self.family(n) in ("trained", "variant")), None)

    def primary(self, pid) -> dict | None:
        return next((p for p in self.fa.get("primary") or [] if p.get("id") == pid), None)

    def level(self) -> float:
        return (self.fa.get("settings") or {}).get("primary_level") or 1 - 0.05 / 3


def decision_text(p: dict, an: A, with_level: bool = True) -> str:
    d = p.get("decision")
    if not d:
        return "—"
    name = lambda n: DECISION_NAME.get(n) or an.short(n)  # noqa: E731
    t = DECISION.get(d, d).format(a=name(p.get("a")), b=name(p.get("b")))
    return t + (" (not equivalence)" if d == "no_significant_difference" and with_level else "")


def delta(p: dict, metric: str, key: str = "ci_primary"):
    d = (((p.get("result") or {}).get("delta") or {}).get(metric)) or {}
    return d.get("value"), d.get(key) or d.get("ci95")


def pending_analysis(S: Sources) -> str:
    final = S.analysis_rel == ANALYSIS_FINAL
    cmd = CMD["final"] if final or "dev_dry_run" not in S.analysis_rel else CMD["dry"]
    extra = ("It runs only after the systems freeze and the frozen real_test AI-panel labels (test lock)."
             if cmd == CMD["final"] else "")
    if final and S.dry_run_exists:
        extra += (f" A dev dry run of the same analysis exists: `{PY} -m consulttrace.report.final_readme --analysis "
                  f"{ANALYSIS_DRY}` shows it here, labelled DEV DRY RUN.")
    return pending(f"`{S.analysis_rel}` does not exist yet", cmd, extra.strip())


# ------------------------------------------------------------------------------------------------------------- blocks
def block_at_a_glance(S: Sources) -> str:
    if not S.fa:
        return pending_analysis(S)
    an = A(S)
    tag = "**DEV DRY RUN (in-sample, real_dev):** " if an.dry else ""
    n_notes, n_st, n_cr = an.counts()
    lines = [f"*{'DEV DRY RUN — in-sample on the real_dev notes, not the final result; ' if an.dry else ''}"
             f"generated from {link(S.analysis_rel)} by `consulttrace.report.final_readme`.*", ""]
    best, base, ours = an.best(), S.comparator, an.ours()

    def fx(n):
        m = an.op(n)
        return f"F2 {f3(m['f2'])} {ci((m.get('ci95') or {}).get('f2'))}" if m else "—"

    if best:
        m = an.op(best)
        who = f"**{an.short(best)}**" + (" (the baseline: a prompted, off-the-shelf LLM)" if best == base else "")
        t = (f"- {tag}★ Highest F2 on {n_notes} {an.split} notes: {who} {fx(best)} (recall {f3(m.get('recall'))}, "
             f"precision {f3(m.get('precision'))}, {f2_(m.get('fp_per_note'))} false alarms per note).")
        if ours and ours != best:
            t += (f" Our main trained system (highest F2 among the headline systems trained on our synthetic notes; "
                  f"a 'best' picked on the test notes is optimistic): {an.short(ours)} {fx(ours)}.")
        if base != best and an.available(base):
            t += f" Baseline {an.short(base)}: {fx(base)}."
        lines.append(t)
    for pid in ("P1", "P2", "P3"):
        p = an.primary(pid)
        if not p:
            continue
        if not p.get("available"):
            lines.append(f"- {tag}{pid} — {QUESTION[pid]} Not available yet ({p.get('reason') or 'no result'}).")
            continue
        r = p.get("result") or {}
        v, c = delta(p, "f2")
        pair = (f"{'LoRA-Qwen' if str(p['a']).startswith('lora') else 'BERT'} trained with vs without look-alikes"
                if p.get("a") in DECISION_NAME else f"{an.short(p['a'])} vs {an.short(p['b'])}")
        lines.append(f"- {tag}{pid} — {QUESTION[pid]} {pair}: F2 "
                     f"{f3((r.get('a') or {}).get('f2'))} vs {f3((r.get('b') or {}).get('f2'))}, ΔF2 {s3(v)} "
                     f"{ci(c, True)} ({level_pct(p.get('level'))} CI) → **{decision_text(p, an)}**.")
    shown = [n for n in ("lora", "bert", base) if an.available(n) and (an.op(n) or {}).get("fp_by_type")]
    if shown:
        tops = {}
        for n in shown:
            fbt = an.op(n)["fp_by_type"]
            tops[n] = max(LOOKALIKES, key=lambda t: (fbt.get(t) or {}).get("fp", 0))
        parts = [f"{an.short(n)} {(an.op(n)['fp_by_type'].get(tops[n]) or {}).get('fp', 0)} of {an.op(n).get('fp', 0)}"
                 + ("" if len(set(tops.values())) == 1 else f" ({TYPE_NAME[tops[n]]})") for n in shown]
        t0 = tops[shown[0]]
        n_t0 = (an.op(shown[0])["fp_by_type"].get(t0) or {}).get("n")
        if len(set(tops.values())) == 1:
            lines.append(f"- {tag}The largest source of false alarms is **{TYPE_NAME[t0]}s** ({t0}; {num(n_t0)} of the "
                         f"{num(n_st)} statements): {', '.join(parts)} false alarms.")
        else:
            lines.append(f"- {tag}Largest false-alarm type per system: {', '.join(parts)} false alarms.")
    return "\n".join(lines)


def block_datasets(S: Sources) -> str:
    d = S.dataset
    if not d:
        return pending("dataset summary", CMD["dataset"])
    syn = d.get("synthetic") or {}
    silver = d.get("real_silver") or {}
    panel_dev = (d.get("real_panel_dev") or {}).get("real_dev") or {}
    panel_test = (d.get("real_panel") or {}).get("real_test") or {}
    L = [f"*Generated from {link(SRC['dataset'])}, {link(SRC['mtsamples'])}, {link(SRC['real_meta'])} and "
         f"{link(SRC['pool'])}. One statement (sentence or list item) is one example.*", "",
         "| Split | Notes | Statements | CRITICAL | Reference labels | Used for |", "|---|---|---|---|---|---|"]
    tot_n = tot_s = 0
    for sp in ("train", "dev", "test_id", "test_ood_generator", "test_ood_specialty"):
        r = syn.get(sp)
        if not r:
            continue
        tot_n, tot_s = tot_n + r["notes"], tot_s + r["statements"]
        L.append(f"| {SPLIT_NAME[sp]} | {num(r['notes'])} | {num(r['statements'])} | {num(r['critical'])} "
                 f"({pct(r['critical'] / r['statements'])}) | planted (by construction) | {SPLIT_USE[sp]} |")
    rd, rt = silver.get("real_dev") or {}, silver.get("real_test") or {}
    if rd:
        crit = (f"{num(panel_dev['critical'])} ({pct(panel_dev['critical'] / panel_dev['statements'])}); silver "
                f"{num(rd.get('critical'))}" if panel_dev else f"silver {num(rd.get('critical'))}")
        L.append(f"| Real dev (MTSamples) | {num(rd['notes'])} | {num(rd['statements'])} | {crit} | AI panel, frozen "
                 f"(silver kept for sensitivity) | thresholds, every model and variant choice, error analysis |")
    if rt:
        crit = (f"{num(panel_test['critical'])} ({pct(panel_test['critical'] / panel_test['statements'])})" if panel_test
                else "pending: AI-panel labels are made only after the systems freeze")
        L.append(f"| Real test (MTSamples) | {num(rt['notes'])} | {num(rt['statements'])} | {crit} | AI panel | the "
                 f"registered final analysis (scored once) |")
    L += ["", f"Synthetic total: {num(tot_n)} notes, {num(tot_s)} statements."]
    meta = S.real_meta or []
    if meta:
        c = collections.Counter
        by = {k: c(r.get(k) for r in meta) for k in ("split", "screen_include", "note_kind", "setting", "specialty_group")}
        L += ["", f"**The {len(meta)} real notes** (text-free metadata, {link(SRC['real_meta'])}): "
              f"{by['split'].get('real_dev', 0)} real_dev / {by['split'].get('real_test', 0)} real_test; screened "
              f"'yes' {by['screen_include'].get('yes', 0)}, 'maybe' {by['screen_include'].get('maybe', 0)}; "
              f"{by['note_kind'].get('specialist_consult', 0)} specialist consults + "
              f"{by['note_kind'].get('admission_hp', 0)} admission H&Ps; {by['setting'].get('inpatient', 0)} inpatient, "
              f"{by['setting'].get('ed', 0)} emergency department, {by['setting'].get('unclear', 0)} unclear; specialty "
              f"group: {by['specialty_group'].get('core', 0)} in the six training specialties, "
              f"{by['specialty_group'].get('heldout', 0)} in the two held-out ones, {by['specialty_group'].get('other', 0)} "
              f"other."]
    m = S.mtsamples
    if m:
        L += ["", f"**Selection funnel** ({link(SRC['mtsamples'])}): {num(m.get('csv_rows'))} CSV rows → "
              f"{num(m.get('rows_with_text'))} with text → {num(m.get('unique_transcriptions'))} unique texts → "
              f"{num(m.get('consult_like'))} consult-like → {num(m.get('consult_like_with_plan'))} with ≥ 2 plan "
              f"statements → {num(m.get('candidates'))} candidates (150–2,000 words) → LLM screening → "
              f"{len(meta) if meta else '80'} selected ('yes' + 'maybe'), stratified into dev and test."]
    p = (S.pool or {}).get("counts")
    if p:
        chk = (S.pool or {}).get("annotated_id_check") or {}
        L += ["", f"**Unlabelled pool** (experiment D; {link(SRC['pool'])}, text-free): {num(p.get('start'))} "
              f"consult-like MTSamples notes outside the annotated 80 → {num(p.get('after_exclude_outpatient'))} without "
              f"outpatient notes → {num(p.get('after_exclude_screened_settings'))} without screened outpatient settings → "
              f"{num(p.get('after_exclude_categories'))} after the category filter → {num(p.get('near_duplicates_dropped'))} "
              f"near-duplicates of the 80 dropped (max word 5-gram Jaccard {chk.get('max_jaccard_kept_to_annotated', '—')}) "
              f"→ **{num(p.get('kept_notes'))} notes, {num(p.get('statements'))} statements**, no human or panel label."]
    return "\n".join(L)


def block_generation(S: Sources) -> str:
    pl, fz = S.plan_v1, S.finalize_v1
    if not pl or not fz:
        return pending("synthetic v1 generation summaries", CMD["generation"])
    o, bg = fz.get("overall") or {}, fz.get("by_generator") or {}
    gens = pl.get("by_generator") or {}
    splits = pl.get("by_split") or {}
    gname = {"gemma-4-26b-a4b": "Gemma-4-26B-A4B", "gpt-oss-120b": "gpt-oss-120b", "qwen3.6-35b-a3b": "Qwen3.6-35B-A3B"}
    L = [f"*Generated from {link(SRC['plan_v1'])} and {link(SRC['finalize_v1'])}.*", "",
         "| Stage | Count |", "|---|---|",
         f"| Scenarios planned (labels fixed before any text) | {num(pl.get('n_scenarios'))}: "
         + ", ".join(f"{SPLIT_NAME.get(k, k).replace('Synthetic ', '')} {num(v)}" for k, v in splits.items()) + " |",
         "| … by generator | " + ", ".join(f"{gname.get(k, k)} {num(v)}" for k, v in gens.items()) + " |",
         f"| Excluded: failed deterministic validation after ≤ 3 attempts | {num(o.get('excluded:validation'))} |",
         f"| Excluded: knowledge-base rule P4 (a home drug written 'continue unchanged' contradicts a critical change) "
         f"| {num(o.get('excluded:kb_correction:P4'))} |",
         f"| Excluded: knowledge-base rule P8 (two contradictory critical items) | {num(o.get('excluded:kb_correction:P8'))} |",
         f"| Excluded: more than 2 unplanted post-discharge recommendations (audit B) | "
         f"{num(o.get('excluded:unplanted_critical'))} |",
         f"| Repaired: unplanted recommendation sentences deleted (≤ 2 per note) | {num(o.get('deleted_sentences'))} "
         f"sentences in {num(o.get('repaired_notes'))} notes |",
         f"| Retyped by the audit: unplanted in-hospital orders → INPATIENT_PLAN | {num(o.get('relabelled_inpatient_plan'))} "
         f"statements |",
         f"| Relabelled by knowledge-base corrections (rules A1–A7, decision D18) | {num(o.get('kb_relabelled_statements'))} "
         f"statements in {num(o.get('kb_relabelled_notes'))} notes |",
         f"| Flagged, kept: auditor disagrees with a planted label (D23) | {num(o.get('audit_binary_disagreement_items'))} "
         f"items in {num(o.get('flag:audit_binary_disagreement'))} notes |",
         f"| **Kept** | **{num(o.get('keep'))}** of {num(pl.get('n_scenarios'))} ("
         + ", ".join(f"{gname.get(k, k)} {num(v.get('keep'))}" for k, v in bg.items()) + ") |"]
    return "\n".join(L)


def block_examples(S: Sources) -> str:
    ex = S.examples
    if not ex:
        return pending("example rows (synthetic dev statements, scenario, stored predictions)", CMD["predictions"])
    st, preds, thr, scen = ex["statements"], ex["preds"], ex["thresholds"], ex["scenario"]
    by_item = {r.get("item_id"): r for r in st.values() if r["note_id"] == EXAMPLE_NOTE and r.get("item_id")}

    def out(name, sid):
        p = preds[name].get(sid)
        return f"{score(p['score'])} → {'**CRITICAL**' if p['pred'] else 'not'}" if p else "—"

    def ref(r):
        t = r["type"] + (f"/{r['subtype']}" if r.get("subtype") else "")
        return t + (" (rule A1 relabel)" if r.get("label_source") == "kb_correction_v1" else "")

    sysn = [s for _, s in EXAMPLE_SYSTEMS]
    L = [f"*Generated from {link(SRC['scenarios_v1'])}, {link(SRC['statements'])} and the stored synthetic-dev predictions "
         f"`results/predictions/{{{','.join(n for n, _ in EXAMPLE_SYSTEMS)}}}/dev.jsonl` (score = the model's probability "
         f"of CRITICAL; decision at each model's synthetic-dev max-F2 threshold: "
         + "; ".join(f"{s} {score(thr[n])}" for n, s in EXAMPLE_SYSTEMS) + "). Synthetic text, no real note.*", "",
         f"**One synthetic dev note** (`{EXAMPLE_NOTE}`, {scen.get('archetype_title', '')}; written by "
         f"{scen.get('generator')}): what the sampler fixed → the sentence the LLM wrote → what the trained models answer.", "",
         f"| Item | Planned label | Controlled attributes | Structured content (scenario) | Sentence in the note | "
         f"{sysn[0]} | {sysn[1]} |", "|---|---|---|---|---|---|---|"]
    items = {i["item_id"]: i for i in scen.get("items") or []}
    for iid in EXAMPLE_ITEMS:
        it, r = items.get(iid), by_item.get(iid)
        if not it or not r:
            continue
        attrs = [it.get("section", ""), f"phrasing: {it.get('phrasing', '')}"]
        if "explicit_post_discharge_cue" in it:
            attrs.append(f"post-discharge cue: {'yes' if it['explicit_post_discharge_cue'] else 'no'}")
        if it.get("matched_entity"):
            attrs.append(f"entity-matched look-alike ({it.get('entity')})")
        lab = it["label"] + (f"/{it['type']}" if it["label"] == "CRITICAL" else "")
        L.append(f"| {iid} | {lab} | {esc('; '.join(a for a in attrs if a))} | {esc(it.get('content', ''))} | "
                 f"{esc(r['text'])} | {out(EXAMPLE_SYSTEMS[0][0], r['statement_id'])} | "
                 f"{out(EXAMPLE_SYSTEMS[1][0], r['statement_id'])} |")
    L += ["", "**Errors of the trained models on synthetic dev, with our reading of the likely cause** (a hypothesis, "
          "not a tested cause):", "",
          f"| Statement | Section | Text | Reference label | {sysn[0]} | {sysn[1]} | Likely cause |",
          "|---|---|---|---|---|---|---|"]
    for sid, cause in ERROR_EXAMPLES:
        r = st.get(sid)
        if not r:
            continue
        L.append(f"| `{sid}` | {esc(r.get('section', ''))} | {esc(r['text'])} | {ref(r)} | "
                 f"{out(EXAMPLE_SYSTEMS[0][0], sid)} | {out(EXAMPLE_SYSTEMS[1][0], sid)} | {esc(cause)} |")
    return "\n".join(L)


def _list_name(an: A, n: str) -> str:
    """A short, comma-free name for lists of systems."""
    return EXTRA_SHORT.get(n) or (F.DISPLAY.get(n) or (None, None))[1] or an.label(n).replace(",", "")


def _not_available(an: A, names) -> str:
    groups = collections.defaultdict(list)
    for n in names:
        reason = an.sysd(n).get("reason") or "unavailable"
        key = "registered but not run (no prediction folders)" if "not found" in reason else reason.split(":")[0]
        groups[key].append(_list_name(an, n))
    return "; ".join(f"{r}: {', '.join(v)}" for r, v in groups.items())


def block_main_table(S: Sources) -> str:
    if not S.fa:
        return pending_analysis(S)
    an = A(S)
    n_notes, n_st, n_cr = an.counts()
    best, base, ours = an.best(), S.comparator, an.ours()
    lat = {}
    for s in (S.latency or {}).get("systems") or []:
        sysname = F.LATENCY_TO_SYSTEM.get(s.get("system"))
        if sysname and not s.get("error"):
            lat[sysname] = (s.get("timed") or {}).get("seconds_per_note")
    head = ["System", "Role", "F2 [95% CI]", "Recall [95% CI]", "Precision", "False alarms / note", "PR-AUC",
            "F2 at synthetic-dev threshold"] + (["Seconds / note (real_dev)"] if lat else [])

    def row(n, marks=True):
        m = an.op(n)
        syn = an.op(n, "synthetic")
        c = m.get("ci95") or {}
        tags = []
        if marks and n == best:
            tags.append("★ best F2")
        if marks and n == base:
            tags.append("baseline")
        if marks and n == ours and n != best:
            tags.append("our best trained")
        name = an.label(n) + (f" **({', '.join(tags)})**" if tags else "")
        f2v = f"**{f3(m.get('f2'))}**" if marks and n == best else f3(m.get("f2"))
        cells = [name, ROLE.get(n, "single seed" if re.search(r"_s1[345]$", n) else ""), f"{f2v} {ci(c.get('f2'))}",
                 f"{f3(m.get('recall'))} {ci(c.get('recall'))}", f3(m.get("precision")), f2_(m.get("fp_per_note")),
                 f3(an.pr_auc(n)), f3((syn or {}).get("f2")) if syn else "—"]
        if lat:
            cells.append(f"{lat[n]:.3f}" if lat.get(n) is not None else "—")
        return "| " + " | ".join(cells) + " |"

    heads = sorted(an.headline(), key=lambda n: -an.op(n)["f2"])
    seen = {an.key(n): n for n in heads}
    others, dup, unavailable = [], [], []
    for n in list(F.ORDER) + [n for n in an.systems if n not in F.ORDER]:
        if n not in an.systems or n in heads:
            continue
        if not an.available(n):
            unavailable.append(n)
            continue
        if not an.op(n):
            continue
        k = an.key(n)
        if k in seen:
            dup.append((n, seen[k]))
            continue
        seen[k] = n
        others.append(n)
    others += [n for n in an.systems if n not in others and n not in heads and n not in unavailable
               and n not in [d for d, _ in dup] and n not in F.ORDER]
    others = list(dict.fromkeys(others))
    tag = "DEV DRY RUN — " if an.dry else ""
    L = [an.banner(), "",
         f"**{tag}Headline systems on {an.where()}**, sorted by F2 (the primary metric):", "",
         "| " + " | ".join(head) + " |", "|" + "---|" * len(head)]
    L += [row(n) for n in heads]
    if others:
        L += ["", f"<details><summary><b>{tag}Every other system on {an.where()}</b> (variants, ablations, single seeds; "
              f"exploratory; {len(others)} rows; click to expand)</summary>", "",
              "| " + " | ".join(head) + " |", "|" + "---|" * len(head)]
        L += [row(n, marks=False) for n in others]
        L += ["", "</details>"]
    lab = an.label_set().get("set") or "?"
    L += ["", f"{n_notes} notes, {num(n_st)} statements, {num(n_cr)} CRITICAL by the `{lab}` labels. Trained scorers: one "
          f"max-F2 threshold on the real_dev notes{' (the same notes: in-sample)' if an.dry else ''}; seed ensembles = "
          f"mean score of seeds 13–15; prompted LLMs: their answers (no threshold, no PR-AUC). [95% CI] = note-level "
          f"bootstrap (2,000 resamples, seed 0). False alarms / note = statements wrongly flagged CRITICAL per note. "
          f"PR-AUC = area under the precision–recall curve of the scores (threshold-free). ★ = highest F2 among the headline "
          f"systems (the deck's rule); baseline = {an.label(base)} (the registered off-the-shelf comparator). Thresholds: "
          f"{link(rel(Path(S.analysis_rel).parent / 'tables' / 'thresholds.csv', S.root))}; every metric of every "
          f"system: {link(rel(Path(S.analysis_rel).parent / 'tables' / 'systems.csv', S.root))}."]
    if lat:
        L[-1] += f" Seconds / note: {link(SRC['latency'])} (real_dev notes, local hardware)."
    else:
        L[-1] += " Latency: see below (pending)."
    if dup:
        L += ["", "Not repeated (same prediction files as a row above): "
              + "; ".join(f"{an.label(d)} = {an.label(o)}" for d, o in dup) + "."]
    if unavailable:
        L += ["", f"Not available in this analysis — {_not_available(an, unavailable)}."]
    return "\n".join(L)


def block_primaries(S: Sources) -> str:
    if not S.fa:
        return pending_analysis(S)
    an = A(S)
    lvl = level_pct(an.level())
    tag = "DEV DRY RUN — " if an.dry else ""
    L = [an.banner(), "",
         f"**{tag}Registered primary comparisons** on {an.where()}: A − B, note-level paired bootstrap, {lvl} intervals "
         f"(Bonferroni over 3 primaries); decided on F2: 'better' only when the interval excludes 0.", "",
         f"| | Question | A − B | F2 A | F2 B | ΔF2 [{lvl} CI] | Δrecall [{lvl} CI] | Δprecision [{lvl} CI] | Decision |",
         "|---|---|---|---|---|---|---|---|---|"]
    nxt = []
    for p in an.fa.get("primary") or []:
        pid = p.get("id")
        if not p.get("available"):
            L.append(f"| {pid} | {QUESTION.get(pid, p.get('question', ''))} | — | | | | | | not available: "
                     f"{esc(p.get('reason') or '')} |")
            continue
        r = p.get("result") or {}
        cells = [pid, QUESTION.get(pid, p.get("question", "")), f"{an.label(p['a'])} − {an.label(p['b'])}",
                 f3((r.get("a") or {}).get("f2")), f3((r.get("b") or {}).get("f2"))]
        for m in ("f2", "recall", "precision"):
            v, c = delta(p, m)
            cells.append(f"{s3(v)} {ci(c, True)}")
        cells.append(f"**{decision_text(p, an, with_level=False)}**")
        L.append("| " + " | ".join(esc(x) if i < 3 else x for i, x in enumerate(cells)) + " |")
        rn = p.get("reported_next_to_it") or {}
        parts = []
        sd = rn.get("synthetic_dev_threshold")
        if sd:
            d = ((sd.get("delta") or {}).get("f2")) or {}
            parts.append(f"synthetic-dev thresholds ΔF2 {s3(d.get('value'))} {ci(d.get('ci95'), True)}")
        pa = rn.get("pr_auc")
        if pa:
            d = pa.get("delta_pr_auc") or {}
            parts.append(f"ΔPR-AUC {s3(d.get('value'))} {ci(d.get('ci95'), True)} ({f3(pa.get('a_pr_auc'))} vs "
                         f"{f3(pa.get('b_pr_auc'))})")
        elif p.get("b") and an.sysd(p["b"]).get("kind") == "pred_only":
            parts.append("ΔPR-AUC — (a prompted LLM has no scores)")
        if parts:
            nxt.append(f"* {pid}: " + "; ".join(parts))
    if nxt:
        L += ["", "Reported next to the primaries (95%, never the decision):", ""] + nxt
    ch = an.fa.get("primary_3_model_choice") or {}
    if ch:
        cand = "; ".join(f"{k}: with-arm PR-AUC {f3(v.get('pr_auc_real_dev'))}"
                         + (f" ({v.get('reason')})" if v.get("pr_auc_real_dev") is None and v.get("reason") else "")
                         for k, v in (ch.get("candidates") or {}).items())
        L += ["", f"P3 model choice (registered rule: {ch.get('rule', '')}; labels `{ch.get('labels', '')}`): {cand} → "
              f"**{ch.get('chosen') or 'not available'}**."]
    # sensitivity
    sens = an.fa.get("sensitivity") or {}
    rows = []
    for key, variant, title in SENS_ROWS:
        kind, _, name = key.partition(":")
        if kind == "labels":
            ls = (sens.get("label_sets") or {}).get(name) or {}
            prims, avail, reason = ls.get(variant) or [], ls.get("available"), ls.get("reason")
        elif kind == "unanimous_r0":
            u = sens.get("unanimous_r0") or {}
            prims, avail, reason = u.get("primaries") or [], u.get("available"), u.get("reason")
        else:
            dd = sens.get("d25_subsets") or {}
            sub = (dd.get("subsets") or {}).get(name) or {}
            prims, avail, reason = sub.get("primaries") or [], dd.get("available") and bool(sub), dd.get("reason")
        if not prims and not avail:
            if reason:
                rows.append((title, "—", "—", {"_": f"not available: {reason}"}))
            continue
        cells, metric, n = {}, None, None
        for p in prims:
            if not p.get("available"):
                cells[p.get("id")] = "not available"
                continue
            metric = metric or p.get("metric")
            r = p.get("result") or {}
            n = n or f"{num(r.get('n_statements'))} ({num(r.get('n_critical'))})"
            v, c = delta(p, p.get("metric") or "f2")
            cells[p.get("id")] = (f"{s3(v)} {ci(c, True)} → {DECISION.get(p.get('decision'), '—').format(a='A', b='B')}")
        rows.append((title, metric or "—", n or "—", cells))
    if rows:
        L += ["", f"**{tag}Sensitivity analyses of the primaries** (registered; by the registration they cannot overturn a primary decision — what changes under each is shown). Cells: Δ = A − B "
              f"of the metric, {lvl} interval → decision at that level; 95% intervals in "
              f"{link(rel(Path(S.analysis_rel).parent / 'tables' / 'sensitivity.csv', S.root))}.", "",
              "| Analysis | Metric | n statements (CRITICAL) | P1 | P2 | P3 |", "|---|---|---|---|---|---|"]
        agree = collections.Counter()
        total = collections.Counter()
        prim_dec = {p.get("id"): p.get("decision") for p in an.fa.get("primary") or [] if p.get("available")}
        for title, metric, n, cells in rows:
            if "_" in cells:
                L.append(f"| {title} | {metric} | {n} | {cells['_']} | | |")
                continue
            L.append(f"| {title} | {metric} | {n} | " + " | ".join(cells.get(pid, "—") for pid in ("P1", "P2", "P3")) + " |")
        for key, variant, _ in SENS_ROWS:
            kind, _, name = key.partition(":")
            if kind == "labels":
                prims = ((sens.get("label_sets") or {}).get(name) or {}).get(variant) or []
            elif kind == "unanimous_r0":
                prims = (sens.get("unanimous_r0") or {}).get("primaries") or []
            else:
                prims = (((sens.get("d25_subsets") or {}).get("subsets") or {}).get(name) or {}).get("primaries") or []
            for p in prims:
                pid = p.get("id")
                if p.get("available") and p.get("metric") == "f2" and pid in prim_dec:
                    total[pid] += 1
                    agree[pid] += p.get("decision") == prim_dec[pid]
        if total:
            L += ["", "Same decision as the registered primary (F2-based analyses): "
                  + "; ".join(f"{pid} {agree[pid]} of {total[pid]}" for pid in ("P1", "P2", "P3") if total[pid]) + "."]
    return "\n".join(L)


def block_secondary(S: Sources) -> str:
    if not S.fa:
        return pending_analysis(S)
    an = A(S)
    tag = "DEV DRY RUN — " if an.dry else ""
    sec = an.fa.get("secondary") or []
    avail = [r for r in sec if r.get("available")]
    L = [an.banner(), "", f"**{tag}Secondary comparisons** on {an.where()} (95% note-level paired bootstrap; exploratory: "
         f"no multiplicity correction, never a registered decision):", "",
         "| A − B | F2 A | F2 B | ΔF2 [95% CI] | Δrecall [95% CI] | ΔPR-AUC [95% CI] | Direction |",
         "|---|---|---|---|---|---|---|"]
    for r in avail:
        res = r.get("result") or {}
        d2 = ((res.get("delta") or {}).get("f2")) or {}
        dr = ((res.get("delta") or {}).get("recall")) or {}
        pa = r.get("pr_auc")
        pas = (f"{s3((pa.get('delta_pr_auc') or {}).get('value'))} {ci((pa.get('delta_pr_auc') or {}).get('ci95'), True)}"
               if pa else "—")
        dirn = DECISION.get(r.get("direction"), r.get("direction") or "—").format(
            a=DECISION_NAME.get(r["a"]) or an.short(r["a"]), b=DECISION_NAME.get(r["b"]) or an.short(r["b"]))
        L.append(f"| {esc(an.label(r['a']))} − {esc(an.label(r['b']))} | {f3((res.get('a') or {}).get('f2'))} | "
                 f"{f3((res.get('b') or {}).get('f2'))} | {s3(d2.get('value'))} {ci(d2.get('ci95'), True)} | "
                 f"{s3(dr.get('value'))} {ci(dr.get('ci95'), True)} | {pas} | {dirn} |")
    if not avail:
        L.append("| no secondary comparison is available yet | | | | | | |")
    na = [r for r in sec if not r.get("available")]
    if na:
        groups = collections.defaultdict(list)
        for r in na:
            reason = (r.get("reason") or "unavailable")
            short = ("the same system on both sides (the v1 version is the final variant)"
                     if reason.startswith("the same system") else
                     "registered but not run (no prediction folders)" if "not found" in reason else reason)
            groups[short].append(f"{_list_name(an, r.get('a'))} − {_list_name(an, r.get('b'))}")
        L += ["", "Not available in this analysis — " + "; ".join(f"{k}: {', '.join(v)}" for k, v in groups.items()) + "."]
    vc = an.fa.get("variant_choice") or {}
    if vc:
        L += ["", f"**{tag}Final variant per trained model** (registered tuning rule: the candidate seed ensemble with the "
              f"highest real_dev PR-AUC; ties: the earlier, simpler candidate):", "",
              "| Final variant | Candidates: real_dev PR-AUC of the seed ensemble | Chosen |", "|---|---|---|"]
        for name, v in vc.items():
            cands = "; ".join(f"{F.VARIANT_TAG.get(k, k)} {f3(c.get('pr_auc_real_dev'))}"
                              + (" (not available)" if c.get("pr_auc_real_dev") is None else "")
                              for k, c in (v.get("candidates") or {}).items())
            ch = v.get("chosen")
            L.append(f"| {an.label(name).split(' (=')[0]} | {cands} | {F.VARIANT_TAG.get(ch, ch) if ch else '—'} "
                     f"({ch or 'none'}) |")
    la = an.fa.get("label_agreement") or {}
    if la:
        L += ["", f"**{tag}Reference labels vs the midterm silver labels** (the registered 'human–silver agreement' "
              f"secondary, now AI panel vs silver):", "",
              "| Split | Statements | Binary agreement | κ binary | Six-way agreement | κ six-way | CRITICAL reference / silver |",
              "|---|---|---|---|---|---|---|"]
        for sp, v in la.items():
            L.append(f"| {sp} | {num(v.get('n'))} | {f3(v.get('binary_agreement'))} | {f3(v.get('kappa_binary'))} | "
                     f"{f3(v.get('six_way_agreement'))} | {f3(v.get('kappa_six_way'))} | {num(v.get('n_critical_reference'))} "
                     f"/ {num(v.get('n_critical_silver'))} |")
    return "\n".join(L)


def block_error_profile(S: Sources) -> str:
    if not S.fa:
        return pending_analysis(S)
    an = A(S)
    tag = "DEV DRY RUN — " if an.dry else ""
    names = sorted(an.headline(), key=lambda n: -an.op(n)["f2"])
    if not names:
        return an.banner() + "\n\nNo system is available yet."
    ref = an.op(names[0]).get("fp_by_type") or {}
    L = [an.banner(), "", f"**{tag}False alarms by the reference type of the flagged statement** ({an.where()}; cell = "
         f"false alarms / statements of that type):", "",
         "| System | All false alarms | " + " | ".join(f"{TYPE_NAME[t].capitalize()} ({t})" for t in LOOKALIKES)
         + " | Misses |", "|" + "---|" * (len(LOOKALIKES) + 3)]
    for n in names:
        m = an.op(n)
        fbt = m.get("fp_by_type") or {}
        L.append(f"| {an.label(n)} | {num(m.get('fp'))} | "
                 + " | ".join(f"{num((fbt.get(t) or {}).get('fp'))} / {num((fbt.get(t) or {}).get('n'))}" for t in LOOKALIKES)
                 + f" | {num(m.get('fn'))} of {num(m.get('n_critical'))} |")
    ip = ref.get("INPATIENT_PLAN") or {}
    if ip.get("n"):
        L += ["", f"In-hospital plans are {num(ip.get('n'))} of the {num(an.counts()[1])} statements."]
    L += ["", f"**{tag}Recall by CRITICAL subtype** ({an.where()}; cell = found / reference CRITICAL statements of that "
          f"subtype) and complete capture (notes in which every CRITICAL statement is flagged):", "",
          "| System | " + " | ".join(f"{SUBTYPE_NAME[s]}" for s in SUBTYPES) + " | Complete capture |",
          "|" + "---|" * (len(SUBTYPES) + 2)]
    for n in names:
        m = an.op(n)
        rbs = m.get("recall_by_subtype") or {}
        L.append(f"| {an.label(n)} | "
                 + " | ".join(f"{num((rbs.get(s) or {}).get('tp'))} / {num((rbs.get(s) or {}).get('n'))}" for s in SUBTYPES)
                 + f" | {num(m.get('n_notes_complete'))} / {num(m.get('n_notes_with_critical'))} notes |")
    L += ["", f"Per-type rates with 95% intervals: {link(rel(Path(S.analysis_rel).parent / 'tables' / 'fp_by_type.csv', S.root))}, "
          f"{link(rel(Path(S.analysis_rel).parent / 'tables' / 'recall_by_subtype.csv', S.root))}; confusion matrices: "
          f"{link(rel(Path(S.analysis_rel).parent / 'tables' / 'confusion.csv', S.root))}."]
    return "\n".join(L)


def block_panel(S: Sources) -> str:
    P = S.panel
    phase_name = {"syn": "Synthetic validation (labels known by construction)", "dev": "real_dev (frozen)",
                  "test": "real_test"}
    srcs = {"syn": SRC["panel_syn"], "dev": SRC["panel_dev"], "test": SRC["panel_test"]}
    present = [link(srcs[k]) for k in ("syn", "dev", "test") if P.get(k)] + ([link(SRC["showcase"])] if S.showcase else [])
    L = [(f"*Generated from {', '.join(present)} (text-free).*" if present else "*No panel statistics yet.*"), "",
         "| Phase | Notes / statements | Round-0 Fleiss κ (6-way / binary) | Unanimous in round 0 | Disputed → consensus "
         "in round 1 / 2 / 3 | Decided by fallback | Final label ≠ round-0 majority (binary changes) |",
         "|---|---|---|---|---|---|---|"]
    for k in ("syn", "dev", "test"):
        s = P.get(k)
        if not s:
            L.append(f"| {phase_name[k]} | {pending('statistics', CMD['panel'].format(phase=k), 'Phase test runs only after the systems freeze.' if k == 'test' else '')} | | | | | |")
            continue
        r0, res, de = s.get("round0") or {}, s.get("resolution") or {}, s.get("deliberation") or {}
        per = res.get("resolved_by_consensus_per_round") or {}
        fb = res.get("fallback") or {}
        L.append(f"| {phase_name[k]} | {num(s.get('n_notes'))} / {num(s.get('n_statements'))} | "
                 f"{f3(r0.get('fleiss_kappa_6way'))} / {f3(r0.get('fleiss_kappa_binary'))} | "
                 f"{pct((r0.get('unanimous_6way') or {}).get('rate'))} | {num(res.get('disputed_after_round0'))} → "
                 f"{' / '.join(num(per.get(str(i), per.get(i, 0))) for i in (1, 2, 3))} | "
                 f"{num(fb.get('majority', 0) + fb.get('majority_tiebreak', 0))} | {num(de.get('changed_by_deliberation'))} "
                 f"({num(de.get('binary_changed'))}) |")
    L += ["", "| Phase | Reference label set | CRITICAL reference / panel | Panel recall | Panel precision | κ binary | κ 6-way |",
          "|---|---|---|---|---|---|---|"]
    for k in ("syn", "dev", "test"):
        s = P.get(k)
        if not s:
            continue
        ref = s.get("reference") or {}
        fin = ref.get("final") or {}
        c = fin.get("critical") or {}
        refname = ("dataset labels (planted)" if ref.get("name") == "dataset" else
                   "silver (earlier LLM annotation, not gold)" if ref.get("name") == "silver" else ref.get("name", "?"))
        L.append(f"| {phase_name[k]} | {refname} | {num(c.get('reference_critical'))} / {num(c.get('panel_critical'))} | "
                 f"{f3(c.get('recall'))} | {f3(c.get('precision'))} | {f3(fin.get('kappa_binary'))} | "
                 f"{f3(fin.get('kappa_6way'))} |")
    sc = S.showcase
    if sc and sc.get("rounds"):
        steps = []
        for rd in sc["rounds"]:
            votes = list((rd.get("votes") or {}).values())
            crit = sum(v.startswith("CRITICAL") for v in votes)
            other = collections.Counter(v for v in votes if not v.startswith("CRITICAL")).most_common(1)
            steps.append(f"round {rd.get('round')}: {crit} CRITICAL – {len(votes) - crit} "
                         f"{other[0][0] if other else 'other'}" if other else f"round {rd.get('round')}: {crit} CRITICAL")
        o = sc.get("outcome") or {}
        L += ["", f"**Deliberation example** ({sc.get('phase')} statement `{sc.get('statement_id')}`, "
              f"{sc.get('section', '').lower()}; MTSamples.com): " + "; ".join(steps)
              + f" → {o.get('label')}/{o.get('subtype')} ({o.get('source')}). The round-0 majority was "
              f"{sc.get('round0_majority')} and the midterm silver label {sc.get('silver_label')}: the minority view won by "
              f"argument. Votes and condensed arguments by role: {link(SRC['showcase'])}."]
    return "\n".join(L)


def _v2_cell(acc: dict | None, cid: str) -> str:
    if not acc:
        return "pending"
    c = next((c for c in acc.get("criteria") or [] if c.get("id") == cid), None)
    if not c or c.get("v2") is None:
        return "pending"
    f = {"C1": pct, "C2": pct, "C3": lambda x: f"{x:.2f}", "C4": lambda x: f"{x:.0f}", "C5": lambda x: f"{x:.3f}",
         "C6": pct}[cid]
    v = f(c["v2"])
    if cid == "C5" and c.get("v1") is not None:
        v += f" vs v1 {f(c['v1'])}" + (f" (v1 − v2 = {c['v1_minus_v2']:+.3f})" if c.get("v1_minus_v2") is not None else "")
    res = {True: "PASS", False: "FAIL"}.get(c.get("pass"), "pending")
    return f"{v} **{res}**"


def block_v2(S: Sources) -> str:
    p1, p2, full = S.v2.get("pilot1"), S.v2.get("pilot2"), S.v2.get("full")
    if not (p1 or p2 or full):
        return pending("data-v2 acceptance check", CMD["v2_pilot"])
    base = full or p1 or p2
    crit = base.get("criteria") or []
    rv = ((base.get("values") or {}).get("real")) or {}
    rs = rv.get("real_dev_silver_labels") or {}
    real = {"C1": pct((rs.get("post_discharge_cue_on_critical") or {}).get("rate")),
            "C2": pct((rs.get("inpatient_cue_on_inpatient_plan") or {}).get("rate")),
            "C3": f"{(rs.get('inpatient_plan_per_critical_all') or {}).get('value', 0):.2f} (all in-hospital plans)" if rs else "—",
            "C4": (f"{(rv.get('length_real_dev_plus_pool') or {}).get('median', 0):.0f} (real_dev "
                   f"{(rv.get('length_real_dev') or {}).get('median', 0):.0f} · pool {(rv.get('length_pool') or {}).get('median', 0):.0f})"
                   if rv else "—"),
            "C5": "—", "C6": "—"}
    fv1 = {"C1": pct, "C2": pct, "C3": lambda x: f"{x:.2f}", "C4": lambda x: f"{x:.0f}", "C5": lambda x: f"{x:.3f}", "C6": pct}
    decision = (full or {}).get("decision")   # gen.v2_acceptance --record-pilot-rejection: v2 rejected on a pilot
    full_done = not decision and bool(full) and any(c.get("v2") is not None for c in full.get("criteria") or [])
    L = ["*Generated from " + ", ".join(link(SRC[f"v2_{k}"]) for k in ("pilot1", "pilot2", "full") if S.v2.get(k))
         + " (`consulttrace.gen.v2_acceptance`; real reference = real_dev with silver labels + the unlabelled MTSamples "
           "pool, never real_test).*", "",
         "| # | Registered criterion | v1 | Real reference | Pilot 1 (prompt note_v4) | Pilot 2 (prompt note_v5) |"
         + ("" if decision else " Full v2 |"),
         "|---|---|---|---|---|---|" + ("" if decision else "---|")]
    for c in crit:
        cid = c["id"]
        v1 = next((x for x in (full or base).get("criteria") or [] if x["id"] == cid), c).get("v1")
        L.append(f"| {cid} | {esc(c.get('criterion', ''))} | {fv1[cid](v1) if v1 is not None else '—'} | {real[cid]} | "
                 f"{_v2_cell(p1, cid)} | {_v2_cell(p2, cid)} |"
                 + ("" if decision else f" {_v2_cell(full if full_done else None, cid)} |"))
    L += ["", "C5 compares v1 and v2 at the same size (pilot: the pilot's number of notes), so its v1 value differs between "
          "a pilot and the full check."]
    hist = []
    if p1:
        st, v = p1.get("v2_status") or {}, ((p1.get("values") or {}).get("v2")) or {}
        hist.append(f"* **Pilot 1** (prompt note_v4, {p1.get('generated_at', '?')}): {num(st.get('generated'))} of "
                    f"{num(st.get('planned'))} planned notes generated, {num(v.get('n_notes'))} kept "
                    f"({', '.join(f'{k} {x}' for k, x in (v.get('notes_by_split') or {}).items())}); overall: "
                    f"{p1.get('overall', '?')}.")
    m = re.search(r"^(\S+ \S+) IST amendment 6 registered", S.prereg or "", re.M)
    hist.append(f"* **Revision 1** (the one revision the pilot rule allows): prompt note_v5, registered as amendment 6"
                + (f" at {m.group(1)}" if m else "") + f" ({link(SRC['prereg'])}).")
    if p2:
        st = p2.get("v2_status") or {}
        hist.append(f"* **Pilot 2** (prompt note_v5, {p2.get('generated_at', '?')}): {num(st.get('generated'))} of "
                    f"{num(st.get('planned'))} notes; overall: {p2.get('overall', '?')}.")
    else:
        hist.append(f"* **Pilot 2** (prompt note_v5, same 96 scenarios): {pending('acceptance', CMD['v2_pilot'])}")
    if decision:
        hist.append(f"* **Decision (registered pilot rule): {decision.get('result', '?')} on pilot 2** — "
                    f"{decision.get('met', '?')} of {decision.get('of', '?')} criteria met, failed "
                    f"{', '.join(decision.get('failed') or [])}; {decision.get('consequence', '')}. No v2 note trains any "
                    f"model ({link(SRC['v2_full'])}; decisions log D43).")
    elif full_done:
        hist.append(f"* **Full v2**: overall **{full.get('overall', '?')}** ({link(SRC['v2_full'])}).")
    else:
        hist.append(f"* **Full v2** (1,512 notes, the registered decision): {pending('acceptance', CMD['v2_full'], 'Runs only if pilot 2 passes every criterion.')}")
    return "\n".join(L + [""] + hist)


def block_scoring_fix(S: Sources) -> str:
    b, f = S.invariance.get("bf16"), S.invariance.get("fp32")
    if not b or not f:
        return pending("batch-invariance logs", CMD["invariance"].format(d="fp32", dtype="float32"))
    n = (b.get("statements") or {}).get("n")
    L = [f"*Generated from {link(SRC['inv_bf16'])} and {link(SRC['inv_fp32'])}: the same {num(n)} real_dev statements "
         f"(seeded sample of all 20 notes) scored by the seed-13 LoRA adapter in batches of 16 and one by one.*", "",
         "| Scoring | Parameter dtypes | max \\|Δp\\| batch 16 vs 1 | mean \\|Δp\\| | p99 \\|Δp\\| | Seconds / 100 statements "
         "(batch 16 / 1) |", "|---|---|---|---|---|---|"]
    for name, d in (("bfloat16 (midterm scoring)", b), ("float32, TF32 off (the fix)", f)):
        bb = d.get("batch_16_vs_1") or {}
        sp = d.get("seconds_per_100_statements") or {}
        dt = ", ".join(f"{k} {v}" for k, v in (d.get("param_dtypes_at_scoring") or {}).items())
        L.append(f"| {name} | {dt} | {g3(bb.get('max_abs_dp'))} | {g3(bb.get('mean_abs_dp'))} | {g3(bb.get('p99_abs_dp'))} | "
                 f"{sp.get('batch_16', '—')} / {sp.get('batch_1', '—')} |")
    return "\n".join(L)


def _md_section(md: str, heading_prefix: str) -> list[str]:
    out, on = [], False
    for line in md.splitlines():
        if line.startswith("## "):
            if on:
                break
            on = line[3:].startswith(heading_prefix)
            continue
        if on:
            out.append(line)
    return out


def _first_table(lines: list[str]) -> list[str]:
    out = []
    for line in lines:
        if line.startswith("|"):
            out.append(line)
        elif out:
            break
    return out


def block_stage2(S: Sources) -> str:
    md = S.stage2_md
    if not md:
        return pending("Stage 2 summary", CMD["stage2"])
    created = ((S.stage2 or {}).get("meta") or {}).get("created", "?")
    kf = [ln for ln in _md_section(md, "Key findings") if ln.startswith("* ")]
    tab = _first_table(_md_section(md, "3."))
    if not kf and not tab:
        return pending("Stage 2 summary in the expected format", CMD["stage2"])
    fix = lambda s: re.sub(r"(?<!summary, )\bsection (\d+)", r"Stage 2 summary section \1", s)  # noqa: E731
    L = [f"*Exploratory (synthetic letters only, labels by construction). Copied from {link(SRC['stage2_md'])}, written by "
         f"`{CMD['stage2']}` from {link(SRC['stage2_json'])} (created {created}); nothing recomputed.*", ""]
    ds = (S.stage2 or {}).get("dataset") or {}
    kept = ds.get("kept") or {}
    if kept:
        L += [f"Data: {num(ds.get('letters_written'))} letters written for {num(ds.get('notes_written'))} synthetic notes "
              f"(a complete and an omission letter per note); {num(kept.get('letters'))} letters of {num(kept.get('notes'))} "
              f"notes pass the deterministic number/entity check ({num(kept.get('letters_complete'))} complete, "
              f"{num(kept.get('letters_omission'))} with omissions): {num(kept.get('pairs'))} (letter, recommendation) pairs, "
              f"{num(kept.get('omitted_pairs'))} of them OMITTED.", ""]
    L += [fix(x) for x in kf]
    if tab:
        L += ["", "Results on the test-split notes, never trained on by Stage 1 (thresholds from the dev-split letters; "
              "threshold-free rankings, splits and paired differences: the summary file):", ""] + tab
    return "\n".join(L)


def block_latency(S: Sources) -> str:
    R = S.latency
    if not R:
        return pending("latency and cost of the final systems on the real_dev notes", CMD["latency"])
    n = R.get("notes") or {}
    hw = (R.get("hardware") or {}).get("string", "?")
    L = [f"*Generated from {link(SRC['latency'])} (created {R.get('created_at', '?')}).* Hardware: {esc(hw)}. Cost: "
         f"{R.get('cost', '?')}. Protocol: {num(n.get('n_notes'))} {n.get('split', '?')} notes "
         f"({num(n.get('n_statements'))} statements), {num(n.get('warmup'))} untimed warm-up note, every other note timed "
         f"on its own; model load and one-off setup reported separately; shared GPU.", "",
         "| System | What | Device, precision | Seconds / note | Statements / s | Peak memory (GiB) | Weights on disk (GiB) "
         "| Load (s) |", "|---|---|---|---|---|---|---|---|"]
    gib = 1024 ** 3
    for s in R.get("systems") or []:
        name = F.LATENCY_NAMES.get(s.get("system"), s.get("system"))
        if s.get("error"):
            L.append(f"| {name} | failed: {esc(s['error'][:100])} | | | | | | |")
            continue
        t = s.get("timed") or {}
        pk = (s.get("memory") or {}).get("peak_bytes")
        dk = (s.get("disk") or {}).get("weights_bytes")
        L.append(f"| {name} | {esc(s.get('description') or s.get('kind', ''))} | {s.get('device', '?')}, "
                 f"{s.get('precision', '?')} | {t.get('seconds_per_note', 0):.3f} | {t.get('statements_per_second', 0):.1f} | "
                 f"{pk / gib:.2f} | {(dk / gib) if dk else 0:.2f} | {s.get('load_seconds', 0):.1f} |"
                 if pk else
                 f"| {name} | {esc(s.get('description') or s.get('kind', ''))} | {s.get('device', '?')}, "
                 f"{s.get('precision', '?')} | {t.get('seconds_per_note', 0):.3f} | {t.get('statements_per_second', 0):.1f} | — "
                 f"| {(dk / gib) if dk else 0:.2f} | {s.get('load_seconds', 0):.1f} |")
    return "\n".join(L)


def block_dev_cases(S: Sources) -> str:
    cases = S.dev_cases
    if isinstance(cases, dict):
        cases = cases.get("cases")
    if not cases:
        return pending("real_dev error cases", f"{PY} -m consulttrace.report.final_examples")
    names = {"bert_best": "BERT (final variant)", "lora_best": "LoRA (final variant)"}
    keys = [k for k in names if any(k in (c.get("decisions") or {}) for c in cases)]
    L = [f"*Generated from {link(SRC['dev_cases'])} (`consulttrace.report.final_examples`): errors of the final systems on "
         "**real_dev** notes only (never real_test), each statement **paraphrased** (no six-word span of the note; real notes: "
         "MTSamples.com), with the AI-panel label, each system's score (its rank among the 1,256 real_dev statements) at its "
         "real-dev threshold, and our reading of the likely cause — a hypothesis, not a tested cause.*", "",
         "| Statement | Section | What it says (paraphrase) | AI-panel label | " + " | ".join(names[k] for k in keys)
         + " | Error | Likely cause |", "|---|---|---|---|" + "---|" * len(keys) + "---|---|"]
    for c in cases:
        cells = []
        for k in keys:
            d = (c.get("decisions") or {}).get(k) or {}
            cells.append("—" if not d else f"{score(d.get('score'))} (#{d.get('rank', '?')}) → "
                         + ("**flagged**" if d.get("flagged") else "not flagged") + (" ✓" if d.get("correct") else " ✗"))
        lab = (c.get("panel_label") or "?") + (f"/{c['panel_subtype']}" if c.get("panel_subtype") else "")
        err = {"false_alarm": "false alarm", "miss": "missed CRITICAL", "missed": "missed CRITICAL"}.get(c.get("error"), c.get("error", ""))
        L.append(f"| `{c.get('statement_id')}` | {esc(c.get('section', ''))} | {esc(c.get('paraphrase', ''))} | {lab} | "
                 + " | ".join(cells) + f" | {err} | {esc(c.get('cause', ''))} |")
    return "\n".join(L)


RENDER = {"at_a_glance": block_at_a_glance, "datasets": block_datasets, "generation": block_generation,
          "examples": block_examples, "dev_cases": block_dev_cases, "main_table": block_main_table, "primaries": block_primaries,
          "secondary": block_secondary, "error_profile": block_error_profile, "panel": block_panel, "v2": block_v2,
          "scoring_fix": block_scoring_fix, "stage2": block_stage2, "latency": block_latency}
assert set(RENDER) == set(BLOCKS)


def generate(S: Sources) -> dict[str, str]:
    """{block name: generated Markdown} for every block."""
    return {name: RENDER[name](S) for name in BLOCKS}


# ----------------------------------------------------------------------------------------------------------------- CLI
def read_text(path: Path) -> str:
    return path.read_text(encoding="utf-8")


def write_text(path: Path, text: str) -> None:
    path.write_text(text, encoding="utf-8", newline="\n")


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0],
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--root", default=str(ROOT), help="folder the result files are read from (default: the repository)")
    ap.add_argument("--analysis", default=None, help=f"final-analysis JSON (default {ANALYSIS_FINAL}; the dev dry run: "
                                                     f"{ANALYSIS_DRY})")
    ap.add_argument("--readme", default=None, help="README to update (default: <root>/README.md)")
    ap.add_argument("--check", action="store_true", help="do not write; exit 1 if any block is stale or missing")
    ap.add_argument("--print", dest="print_block", choices=BLOCKS + ("all",), help="print generated block(s) and exit")
    a = ap.parse_args(argv)
    root = Path(a.root).resolve()
    S = Sources.load(root, a.analysis)
    gen = generate(S)
    if a.print_block:
        for name in (BLOCKS if a.print_block == "all" else (a.print_block,)):
            print(f"<!-- results:{name}:start -->{content(gen[name])}<!-- results:{name}:end -->\n")
        return 0
    readme = Path(a.readme) if a.readme else root / README
    try:
        text = read_text(readme)
        new, changed, missing = update(text, gen)
    except MarkerError as e:
        print(f"{readme}: {e}", file=sys.stderr)
        return 2
    src = f"analysis {S.analysis_rel}" + (" (missing: blocks show 'pending')" if S.fa is None else
                                          f" (mode {S.fa.get('mode', '?')})")
    if a.check:
        if not changed and not missing:
            print(f"README blocks up to date ({len(gen)} blocks; {src}).")
            return 0
        for name in changed:
            old_span = parse_blocks(text)[name]
            diff = difflib.unified_diff(text[old_span[0]:old_span[1]].splitlines(), content(gen[name]).splitlines(),
                                        f"README {name}", f"generated {name}", lineterm="", n=0)
            print(f"STALE block {name!r}:", *list(diff)[:12], sep="\n  ")
        for name in missing:
            print(f"MISSING block {name!r}: no <!-- results:{name}:start/end --> markers in {readme.name}")
        recorded = re.findall(r"Source: \[`([^`]+final_analysis\.json)`\]", text)
        if recorded and S.analysis_rel not in recorded:
            print(f"hint: the README blocks were generated from {sorted(set(recorded))}; this check used {S.analysis_rel} "
                  f"(pass --analysis to check against the same file)")
        print(f"{len(changed)} stale, {len(missing)} missing ({src}).")
        return 1
    if new != text:
        write_text(readme, new)
    print(f"{readme.name}: {len(changed)} block(s) updated {changed if changed else ''}; {len(gen) - len(changed) - len(missing)} "
          f"unchanged; {src}." + (f" Not in the README (no markers): {missing}." if missing else ""))
    return 0


if __name__ == "__main__":
    sys.exit(main())
