"""Every measured or computed number of the written report (paper/ConsultTrace_paper.tex) as a LaTeX macro, written to
paper/numbers.tex from the result files.

    PYTHONPATH=src .venv/bin/python -m consulttrace.report.paper_numbers                # write paper/numbers.tex
    PYTHONPATH=src .venv/bin/python -m consulttrace.report.paper_numbers --check        # exit 1 if numbers.tex is stale
    PYTHONPATH=src .venv/bin/python -m consulttrace.report.paper_numbers --source PATH  # read another final-analysis JSON
    PYTHONPATH=src .venv/bin/python -m consulttrace.report.paper_numbers --abstract-length   # the abstract's length

The paper types no measured number: it uses the macros of paper/numbers.tex (\\BertFtwo, \\PoneDeltaFtwo, \\PanelKappaDev,
\\LatencyBertNote, ... and whole table rows such as \\MainRowsPrompted). They are formatted with the helpers of the README's
generated blocks (consulttrace.report.final_readme: metrics 3 decimals, false alarms per note 2, the same [lo, hi] interval
style, the same decision wording), from the same files, so the paper and the README cannot disagree. No metric is
recomputed; the only arithmetic is on reported values (a recall from its counts, false alarms per note, speed-ups from the
latency table, counts over the sensitivity analyses).

Results source. results/final/final_analysis.json (the registered final analysis) when it exists, else its dev dry run
results/final/dev_dry_run/final_analysis.json (same schema; in-sample on the 20 real_dev notes); --source overrides both. An
analysis whose `mode` is not "final" writes \\draftnumberstrue: the paper then shows a red DRAFT banner on page 1 and its
TODO(final) boxes. The AI-panel statistics of the real_test notes (data/real/panel/test/final/stats.json) are read only for a
final-mode analysis and only if that file exists; nothing else under data/real/panel/test/ is opened, and no real_test
prediction or label file is ever read (every real_test number comes from the final analysis). The dev dry run is always read
as well: it supplies the dev-only evidence (\\Dev... macros) that the discussion cites in both modes.

Other inputs (all public and text-free): the dataset, MTSamples and pool summaries, the synthetic generation and QA summaries,
the knowledge base, the EDA statistics, the AI-panel statistics of the synthetic check and of real_dev, the deliberation
showcase, the data-v2 acceptance files, the batch-invariance logs, a few training logs (realized training-set sizes), the
concrete-example files, the latency benchmark, the Stage-2 results, the registration log, the log of authorised real_test
label reads (SRC below; the appendix's registration timeline comes from the two logs) and the systems table written with the
selected analysis (tables/systems.csv next to it: F2 at the real_dev and at the synthetic-dev threshold of every scored
system, for the threshold-transfer macros). The SHA-256 of every input is written
into the header of numbers.tex, so --check also fails when a source changed. A missing input gives "---" (or a "pending" table
row), never an undefined macro.

Exit codes: 0 written / up to date; 1 (--check) numbers.tex missing or stale; 2 the --source analysis cannot be read.
"""
from __future__ import annotations

import argparse
import collections
import difflib
import hashlib
import json
import re
import statistics
import sys
from dataclasses import dataclass, field
from decimal import ROUND_HALF_UP, Decimal
from pathlib import Path

from consulttrace.report import final_figures as F
from consulttrace.report import final_readme as FR

ROOT = FR.ROOT
OUT = "paper/numbers.tex"
ANALYSIS_FINAL = FR.ANALYSIS_FINAL
ANALYSIS_DRY = FR.ANALYSIS_DRY
PANEL_TEST = "data/real/panel/test/final/stats.json"   # final mode only (see the module docstring)
SRC = {
    "dataset": "data/processed/dataset_summary.json",
    "mtsamples": "data/real/mtsamples_stats.json",
    "real_meta": "data/processed/real80_notes_meta.jsonl",
    "pool": "data/real/distill/pool_manifest.json",
    "teacher": "data/real/distill/teacher_summary.json",
    "plan_v1": "data/synthetic/v1/plan_summary.json",
    "finalize_v1": "data/synthetic/v1/finalize_summary.json",
    "qa": "reviews/testing_agents/qa_synthetic_review_summary.json",
    "kb_corrections": "configs/kb/corrections_v1.jsonl",
    "eda": "reports/eda/eda_stats.json",
    "panel_syn": "data/synthetic/panel_validation/final/stats.json",
    "panel_dev": "data/real/panel/dev/final/stats.json",
    "showcase": "results/final/showcase/panel_deliberation_showcase.json",
    "v2_pilot1": "data/synthetic/v2_pilot1/acceptance_pilot.json",
    "v2_pilot2": "data/synthetic/v2/acceptance_pilot.json",
    "v2_full": "data/synthetic/v2/acceptance.json",
    "inv_bf16": "results/experiment_logs/invariance_bf16.json",
    "inv_fp32": "results/experiment_logs/invariance_fp32.json",
    "log_lora": "results/experiment_logs/qwen2.5-1.5b_lora.json",
    "log_lora_t1": "results/experiment_logs/lora_T1ep2_v1_s13.json",
    "log_lora_t2": "results/experiment_logs/lora_T2os_v1_s13.json",
    "log_bert_lwith": "results/experiment_logs/bert_Lwith_v1_s13.json",
    "log_lora_lwith": "results/experiment_logs/lora_Lwith_v1_s13.json",
    "log_bert_r1": "results/experiment_logs/bert_R1_s13.json",
    "log_bert_s1": "results/experiment_logs/bert_S_f1_s13.json",
    "log_bert_s2": "results/experiment_logs/bert_S_f2_s13.json",
    "log_bert_d": "results/experiment_logs/bert_D_s13.json",
    "log_lora_d": "results/experiment_logs/lora_D_s13.json",
    "syn_example": "results/final/examples/syn_example.json",
    "dev_cases": "results/final/examples/dev_cases.json",
    "latency": "results/final/latency.json",
    "stage2": "results/stage2/stage2_results.json",
    "config": "configs/final_analysis.yaml",
    "prereg_log": "logs/preregistration.log",
    "test_reads": "logs/test_label_reads.jsonl",
    "midterm_cmp": "results/metrics/comparisons_real_test.json",
    "midterm_summary": "results/metrics/summary.csv",
    "posthoc": "results/final/posthoc_dev_checks.json",
    "open_weight": "results/final/panel_open_weight_check.json",
}
KB_GLOB = "configs/kb/*.yaml"
SYSTEMS_TABLE = "tables/systems.csv"   # next to the selected final-analysis JSON (results/final/tables/systems.csv)
JSONL = {"real_meta", "kb_corrections", "test_reads"}
YAML = {"config"}
TEXT = {"prereg_log"}
CSV = {"midterm_summary"}

# Macro-name stem of every system of configs/final_analysis.yaml (letters only: TeX control words cannot hold digits).
SYSKEY = {
    "lora": "Lora", "lora_twin": "Twin", "bert": "Bert", "llama": "Llama", "gptoss": "Gptoss", "llama_realdev_shot": "LlamaShot",
    "lora_best": "LoraFinal", "bert_best": "BertFinal", "lora_T1": "LoraTone", "lora_T2": "LoraTtwo", "lora_v2": "LoraVtwo",
    "bert_T1": "BertTone", "bert_T2": "BertTtwo", "bert_v2": "BertVtwo", "lora_S": "LoraS", "bert_S": "BertS",
    "bert_D": "BertD", "lora_D": "LoraD", "lora_lookalikes_with": "LoraWith", "lora_lookalikes_without": "LoraWithout",
    "bert_lookalikes_with": "BertWith", "bert_lookalikes_without": "BertWithout", "lora_R0": "LoraRzero", "lora_R1": "LoraRone",
    "lora_R2": "LoraRtwo", "bert_R0": "BertRzero", "bert_R1": "BertRone", "bert_R2": "BertRtwo",
    "bert_s13": "BertSeedThirteen", "bert_s14": "BertSeedFourteen", "bert_s15": "BertSeedFifteen",
    "lora_s13": "LoraSeedThirteen", "lora_s14": "LoraSeedFourteen", "lora_s15": "LoraSeedFifteen",
}
# The secondary pairs of configs/final_analysis.yaml (A - B), plus the final-variant pairs; their macros always exist.
SECONDARY = (("bert", "gptoss"), ("lora", "gptoss"), ("lora", "llama"), ("llama_realdev_shot", "llama"),
             ("bert", "llama_realdev_shot"), ("lora", "llama_realdev_shot"), ("bert_S", "bert"), ("lora_S", "lora"),
             ("bert_S", "llama"), ("lora_S", "llama"), ("bert_R1", "bert_R2"), ("bert_R1", "bert_R0"), ("lora_R1", "lora_R2"),
             ("lora_R1", "lora_R0"), ("bert_D", "bert"), ("bert_D", "llama"), ("bert_D", "bert_S"), ("lora_D", "lora"),
             ("lora_D", "llama"), ("lora_best", "lora"), ("lora_best", "llama"), ("bert_best", "bert"), ("bert_best", "llama"))
# The secondary comparisons the main text shows (the rest is in the appendix).
SECONDARY_MAIN = (("bert_D", "bert"), ("bert_D", "llama"), ("bert_D", "bert_S"), ("lora_D", "lora"), ("bert_S", "bert"),
                  ("lora_S", "lora"), ("bert_best", "bert"), ("llama_realdev_shot", "llama"), ("bert", "llama_realdev_shot"),
                  ("bert_R1", "bert_R2"), ("bert", "gptoss"))
# Systems whose dry-run (dev) numbers the discussion cites in both modes (\Dev... macros).
DEV_SYSTEMS = ("lora", "lora_twin", "bert", "llama", "gptoss", "llama_realdev_shot", "bert_best", "lora_best", "bert_S",
               "lora_S", "bert_D", "lora_D")
LOOKALIKE_COLS = ("INPATIENT_PLAN", "OTHER", "HISTORY", "DONE_INPATIENT", "RULED_OUT")   # = final_readme.LOOKALIKES
PHASES = (("syn", "Syn"), ("dev", "Dev"), ("test", "Test"))
DASH = "---"
NUMBER_WORD = {0: "none", 1: "one", 2: "two", 3: "three", 4: "four", 5: "five", 6: "six", 7: "seven", 8: "eight",
               9: "nine", 10: "ten"}
# Table names (concise forms of final_figures.DISPLAY; the same systems) and the short names that differ from the README's.
PAPER_NAME = {
    "llama": "Llama-3.3-70B, zero-shot", "gptoss": "gpt-oss-120b, zero-shot",
    "llama_realdev_shot": "Llama-3.3-70B, 2-shot", "bert": "Bio_ClinicalBERT",
    "lora": "Qwen2.5-1.5B + LoRA", "lora_twin": "Qwen2.5-1.5B, untrained",
    "bert_best": "BERT, final variant", "lora_best": "LoRA-Qwen, final variant",
    "bert_D": "BERT-D (+ Llama-labelled pool)", "lora_D": "LoRA-D (+ Llama-labelled pool)",
    "bert_S": "BERT-S (+ one real_dev fold)", "lora_S": "LoRA-S (+ one real_dev fold)",
    "bert_T1": "BERT-T1 (label smoothing)", "bert_T2": "BERT-T2 (weighted in-hospital look-alikes)",
    "lora_T1": "LoRA-T1 (2 epochs)", "lora_T2": "LoRA-T2 (oversampled in-hospital look-alikes)",
    "bert_lookalikes_with": "BERT, with look-alikes (L arm)", "bert_lookalikes_without": "BERT, without look-alikes (L arm)",
    "lora_lookalikes_with": "LoRA-Qwen, with look-alikes (L arm)",
    "lora_lookalikes_without": "LoRA-Qwen, without look-alikes (L arm)",
    "bert_R0": "BERT R0 (full v1 training set)", "bert_R1": "BERT R1 (no A1-relabelled positives)",
    "bert_R2": "BERT R2 (no random positives)", "lora_R0": "LoRA R0 (full v1 training set)",
    "lora_R1": "LoRA R1 (no A1-relabelled positives)", "lora_R2": "LoRA R2 (no random positives)",
}
PAPER_SHORT = {"bert_S": "BERT-S", "lora_S": "LoRA-S", "gptoss": "gpt-oss-120b"}
LATENCY_NAME = {"llm_gptoss120b_zero": "gpt-oss-120b"}  # the paper writes the model name as its publisher does
TYPE_LABEL = {"CRITICAL": "critical", "HISTORY": "history", "RULED_OUT": "ruled out", "DONE_INPATIENT": "done in hospital",
              "INPATIENT_PLAN": "in-hospital plan", "OTHER": "other"}
# Macro stems of the CRITICAL subtypes (final_readme.SUBTYPES) and of the registered sensitivity analyses (SENS_ROWS).
SUBKEY = {"MED_START": "NewDrug", "MED_CHANGE": "DrugChange", "FOLLOW_UP_TEST": "FollowUpTest",
          "FOLLOW_UP_VISIT": "FollowUpVisit", "MONITORING": "Monitoring", "RESTRICTION": "Restriction"}
SENSKEY = {("labels:silver", "thresholds_rechosen"): "SilverRechosen", ("labels:silver", "thresholds_fixed"): "SilverFixed",
           ("labels:panel_r0maj", "thresholds_rechosen"): "RzeroRechosen",
           ("labels:panel_r0maj", "thresholds_fixed"): "RzeroFixed", ("unanimous_r0", None): "Unanimous",
           ("d25:without_a1_decided", None): "WithoutAone", ("d25:both_annotators_critical", None): "BothCritical",
           ("d25:adjudication_decided_positives", None): "Adjudicated", ("d25:screened_yes_notes", None): "ScreenedYes",
           ("d25:without_uncertain", None): "WithoutUncertain"}
# The registration timeline (paper appendix): an entry of logs/preregistration.log, found by its text, and its description.
TIMELINE = (
    ("D25 sensitivity block added", "the earlier analysis: its primary comparisons and decision rule, before any result of "
                                    "the compared systems; D25 sensitivity subsets"),
    ("D30 final_analysis block added", "the final analysis: the same test notes (second, disclosed use), firewall, systems, "
                                       "three primaries, Bonferroni 98.33%"),
    ("final_analysis_amendment_1 added", "amendment 1: seed ensembles as primary systems, P3 model rule, worked-example Llama, "
                                         "freeze (written after two LoRA seeds' silver-label test results of the earlier "
                                         "analysis were visible; it restated the seed-mean rule registered two hours "
                                         "earlier)"),
    ("amendment 2 registered", "amendment 2: AI panel replaces human labels; L, R, S, tuning; data-v2 criteria; float32 "
                               "scoring; test lock; label-source sensitivity analyses"),
    ("amendment 3 registered", "amendment 3: data-v2 implementation and pilot rule"),
    ("amendment 4 registered", "amendment 4: panel prompts frozen after the check on synthetic notes"),
    ("real_dev AI-panel labels frozen", "real_dev panel labels frozen, before any threshold or choice used them"),
    ("amendment 5 registered", "amendment 5: distillation arm D; scope of R and of LoRA scoring"),
    ("amendment 6 registered", "amendment 6: data-v2 revision 1 after the first pilot"),
    ("amendment 6 pilot-1 numbers corrected", "amendment 6 corrected: pilot-1 numbers quoted from the committed post-audit "
                                              "acceptance file; decision unchanged"),
    ("data-v2 decision", "data v2 rejected on its second pilot under the registered rule"),
    ("primary-3 model choice", "P3 model chosen on real_dev by the registered rule "
                               "(results/final/ablation_model_choice.json)"),
    ("final-variant choice", "final variants chosen on real_dev by the registered rule (results/final/variant_choice.json)"),
    ("SYSTEMS FREEZE", "systems freeze: prediction files, thresholds, checkpoints and adapters hashed "
                       "(results/final_freeze_manifest.json); no real_test panel packet or label existed"),
    ("real_test AI-panel labels frozen", "real_test panel labels frozen (logs/registration/test_panel_labels.sha256 and "
                                         ".ots); no real_test metric computed with them"),
)
TIMELINE_KEY = {"D25 sensitivity block added": "Midterm", "D30 final_analysis block added": "FinalAnalysis",
                "final_analysis_amendment_1 added": "AmendmentOne", "amendment 2 registered": "AmendmentTwo",
                "primary-3 model choice": "PthreeChoice", "final-variant choice": "VariantChoice",
                "SYSTEMS FREEZE": "SystemsFreeze", "real_dev AI-panel labels frozen": "DevLabelsFrozen",
                "real_test AI-panel labels frozen": "TestLabelsFrozen"}


# ----------------------------------------------------------------------------------------------------------- file access
def _read_bytes(path: Path) -> bytes | None:
    try:
        return path.read_bytes()
    except OSError:
        return None


def _exists(path: Path) -> bool:
    return path.is_file()


def _glob(root: Path, pattern: str) -> list[str]:
    return sorted(p.relative_to(root).as_posix() for p in root.glob(pattern) if not p.name.startswith("_"))


def read_text(path: Path) -> str | None:
    b = _read_bytes(path)
    return None if b is None else b.decode("utf-8")


def write_text(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text, encoding="utf-8", newline="\n")


def _parse(raw: bytes | None, kind: str):
    if raw is None:
        return None
    try:
        text = raw.decode("utf-8")
        if kind == "text":
            return text
        if kind == "csv":
            import csv
            import io
            return list(csv.DictReader(io.StringIO(text)))
        if kind == "jsonl":
            return [json.loads(line) for line in text.splitlines() if line.strip()]
        if kind == "yaml":
            import yaml
            return yaml.safe_load(text)
        return json.loads(text)
    except ValueError:
        return None
    except Exception:  # yaml errors: an unreadable configuration counts as missing
        return None


# -------------------------------------------------------------------------------------------------------------- inputs
@dataclass
class Inputs:
    """Everything numbers.tex is built from (None = missing). Build with load(); tests build it directly."""
    analysis_rel: str = ANALYSIS_DRY
    fa: dict | None = None
    dry: dict | None = None
    data: dict = field(default_factory=dict)
    kb: dict = field(default_factory=dict)          # relative path -> parsed knowledge-base YAML
    panel_test: dict | None = None
    hashes: dict = field(default_factory=dict)      # relative path -> sha256 hex, or None when missing

    @property
    def final(self) -> bool:
        return bool(self.fa) and self.fa.get("mode") == "final"

    @property
    def draft(self) -> bool:
        return not self.final

    def get(self, key: str):
        return self.data.get(key)


def rel(path, root: Path) -> str:
    return FR.rel(path, root)


def select_analysis(root: Path, source: str | None = None) -> str:
    """The final-analysis file to read: --source, else the registered final analysis, else its dev dry run."""
    if source:
        return rel(source, root)
    return ANALYSIS_FINAL if _exists(root / ANALYSIS_FINAL) else ANALYSIS_DRY


def load(root=ROOT, source: str | None = None) -> Inputs:
    root = Path(root)
    hashes: dict[str, str | None] = {}

    def get(relpath: str, kind: str = "json"):
        raw = _read_bytes(root / relpath)
        hashes[relpath] = hashlib.sha256(raw).hexdigest() if raw is not None else None
        return _parse(raw, kind)

    a_rel = select_analysis(root, source)
    fa = get(a_rel)
    if not source and a_rel != ANALYSIS_FINAL:
        hashes[ANALYSIS_FINAL] = None                 # absent (else selected): --check notices when it appears
    dry = fa if a_rel == ANALYSIS_DRY else get(ANALYSIS_DRY)
    data = {k: get(p, "jsonl" if k in JSONL else "yaml" if k in YAML else "text" if k in TEXT else "csv" if k in CSV
                   else "json") for k, p in SRC.items()}
    data["systems_table"] = get((Path(a_rel).parent / SYSTEMS_TABLE).as_posix(), "csv")   # the analysis' own table
    kb = {p: get(p, "yaml") for p in _glob(root, KB_GLOB)}
    inp = Inputs(analysis_rel=a_rel, fa=fa, dry=dry, data=data, kb=kb, hashes=hashes)
    if inp.final:                                     # the test-phase panel statistics: final mode only
        inp.panel_test = get(PANEL_TEST) if _exists(root / PANEL_TEST) else None
        hashes.setdefault(PANEL_TEST, None)
    return inp


# ---------------------------------------------------------------------------------------------------- LaTeX formatting
TEX_SPECIAL = {"\\": r"\textbackslash{}", "{": r"\{", "}": r"\}", "$": r"\$", "&": r"\&", "#": r"\#",
               "^": r"\textasciicircum{}", "_": r"\_", "%": r"\%", "~": r"\textasciitilde{}"}
TEX_UNICODE = {"—": "---", "–": "--", "−": r"\textminus{}", "→": r"$\rightarrow$", "←": r"$\leftarrow$", "≥": r"$\geq$",
               "≤": r"$\leq$", "×": r"$\times$", "Δ": r"$\Delta$", "κ": r"$\kappa$", "β": r"$\beta$", "·": r"$\cdot$",
               "★": r"$\star$", "✓": r"\checkmark{}", "✗": r"$\times$", "’": "'", "‘": "`", "“": "``", "”": "''",
               "…": r"\dots{}", "±": r"$\pm$", "≈": r"$\approx$", "\u00a0": "~", "≠": r"$\neq$", "°": r"$^\circ$",
               "§": r"\S{}", "µ": r"$\mu$", "\u2009": r"\,", "\u202f": r"\,"}
MACRO_NAME = re.compile(r"[A-Za-z]+")


def tex(s) -> str:
    """Plain text (a label, a name, a paraphrase) as LaTeX: special characters escaped, symbols spelled as commands."""
    out = []
    for ch in str(s):
        if ch in TEX_SPECIAL:
            out.append(TEX_SPECIAL[ch])
        elif ch in TEX_UNICODE:
            out.append(TEX_UNICODE[ch])
        elif ord(ch) < 128 or ch.isalpha():
            out.append(ch if ch not in "\n\r\t" else " ")
        else:
            out.append("?")
    return "".join(out)


_SCI = re.compile(r"^([+-]?\d+(?:\.\d+)?)e([+-]\d+)$")


def texnum(s) -> str:
    """A number formatted by the README helpers ("0.721", "-0.081 [-0.231, +0.065]", "3.1%", "1,256", "5.02e-06", "—") as
    LaTeX: a true minus sign, an escaped percent sign, scientific notation as a power of ten."""
    s = str(s).strip()
    m = _SCI.match(s)
    if m:
        return f"${m.group(1)}\\times 10^{{{int(m.group(2))}}}$"
    s = s.replace("—", DASH).replace("–", "--").replace("−", "-").replace("%", r"\%")
    return re.sub(r"(?<![\w.])-(?=\d)", r"\\textminus{}", s)


def mname(*parts) -> str:
    """CamelCase macro name of letters only; digits are spelled out (P1 -> Pone)."""
    words = {"0": "zero", "1": "one", "2": "two", "3": "three", "4": "four", "5": "five", "6": "six", "7": "seven",
             "8": "eight", "9": "nine"}
    out = []
    for p in parts:
        for tok in re.split(r"[^A-Za-z0-9]+", str(p)):
            if not tok:
                continue
            tok = "".join(words[c] if c.isdigit() else c for c in tok)
            out.append(tok[0].upper() + tok[1:])
    return "".join(out)


def syskey(name: str) -> str:
    return SYSKEY.get(name) or mname(name)


class Macros:
    """Ordered macro definitions; names are checked (letters only, unique)."""

    def __init__(self):
        self.defs: dict[str, str] = {}
        self.sections: list[tuple[str, list[str]]] = []

    def section(self, title: str) -> None:
        self.sections.append((title, []))

    def raw(self, name: str, body: str) -> None:
        if not MACRO_NAME.fullmatch(name):
            raise ValueError(f"invalid macro name {name!r} (letters only)")
        if name in self.defs:
            raise ValueError(f"macro {name!r} defined twice")
        self.defs[name] = body
        if not self.sections:
            self.section("macros")
        self.sections[-1][1].append(name)

    def num(self, name: str, value) -> None:
        self.raw(name, texnum(value if value not in (None, "") else "—"))

    def text(self, name: str, value) -> None:
        self.raw(name, tex(value) if value not in (None, "") else DASH)

    def render_defs(self) -> list[str]:
        lines = []
        for title, names in self.sections:
            if not names:
                continue
            lines += ["", f"% --- {title}"]
            for n in names:
                body = self.defs[n]
                lines.append(f"\\newcommand{{\\{n}}}{{{body}}}" if "\n" not in body
                             else f"\\newcommand{{\\{n}}}{{%\n{body}}}")
        return lines


def f3(x) -> str:
    return FR.f3(x)


def s3(x) -> str:
    return FR.s3(x)


def f2(x) -> str:
    return FR.f2_(x)


def num(x) -> str:
    return FR.num(x)


def pct(x, d: int = 1) -> str:
    return FR.pct(x, d)


def ci(c, signed: bool = False) -> str:
    return FR.ci(c, signed)


def ci2(c, signed: bool = False) -> str:
    """A 95% interval at 2 decimals (Stage-2 style)."""
    if not c or len(c) != 2 or None in c:
        return ""
    f = (lambda x: f"{x:+.2f}") if signed else (lambda x: f"{x:.2f}")
    return f"[{f(c[0])}, {f(c[1])}]"


def d2(x, signed: bool = False) -> str:
    if x is None:
        return "—"
    return f"{x:+.2f}" if signed else f"{x:.2f}"


def row(cells) -> str:
    return " & ".join(cells) + r" \\"


def pending_row(ncols: int, what: str = "pending") -> str:
    return rf"\multicolumn{{{ncols}}}{{l}}{{\emph{{{tex(what)}}}}} \\"


def dig(d, *keys, default=None):
    for k in keys:
        if not isinstance(d, dict):
            return default
        d = d.get(k)
    return default if d is None else d


# ------------------------------------------------------------------------------------------------------ analysis view
def view(fa: dict | None, comparator: str) -> FR.A:
    return FR.A(FR.Sources(fa=fa or {}, analysis_rel=ANALYSIS_DRY, comparator=comparator))


def pname(an: FR.A, n: str) -> str:
    """Display name in tables: a concise version of the deck's long name, with the chosen candidate of a final variant."""
    ch = an.chosen(n)
    if n in PAPER_NAME:
        return PAPER_NAME[n] + (f" ({F.VARIANT_TAG.get(ch, ch)})" if ch else "")
    base = (F.DISPLAY.get(n) or (None,))[0] or an.label(n)
    return f"{base} ({F.VARIANT_TAG.get(ch, ch)})" if ch else base


def pshort(an: FR.A, n: str) -> str:
    """Short name in text and narrow tables: the README's short names, with BERT-S / LoRA-S for the cross-fit arms."""
    return PAPER_SHORT.get(n) or an.short(n)


def direction(an: FR.A, r: dict, a: str, b: str) -> str:
    """The README's decision wording ('<A> better', 'no significant difference detected') with the paper's short names."""
    return FR.DECISION.get(r.get("direction") or r.get("decision"), "—").format(
        a=FR.DECISION_NAME.get(a) or pshort(an, a), b=FR.DECISION_NAME.get(b) or pshort(an, b))


def type_label(label: str | None, subtype: str | None = None) -> str:
    """'critical (drug change)', 'in-hospital plan', ...: the label names of the README's tables."""
    t = TYPE_LABEL.get(label or "", (label or "?").replace("_", " ").lower())
    return f"{t} ({FR.SUBTYPE_NAME.get(subtype, subtype)})" if subtype else t


def listname(an: FR.A, n: str) -> str:
    """A short name for lists of systems (the README's EXTRA_SHORT / the deck's short names)."""
    return FR.EXTRA_SHORT.get(n) or (F.DISPLAY.get(n) or (None, None))[1] or an.label(n)


def comparator(inp: Inputs) -> str:
    return dig(inp.get("config"), "secondary", "comparator") or "llama"


# ------------------------------------------------------------------------------------------------------------ sections
def sec_mode(M: Macros, inp: Inputs) -> None:
    M.section("mode: draft (dev dry run) or final (registered analysis)")
    M.raw("PaperNumbersMode", "final" if inp.final else "draft")
    fa = inp.fa or {}
    an = view(inp.fa, comparator(inp))
    n_notes, n_st, n_cr = an.counts()
    M.text("AnalysisFile", inp.analysis_rel)
    M.text("AnalysisCreated", (fa.get("created") or "")[:16].replace("T", " ") or None)
    M.text("AnalysisMode", fa.get("mode"))
    M.text("EvalSplit", an.split)
    M.num("EvalNotes", num(n_notes))
    M.num("EvalStatements", num(n_st))
    M.num("EvalCritical", num(n_cr))
    M.num("EvalCriticalPct", pct(n_cr / n_st) if n_cr is not None and n_st else None)
    M.text("EvalLabelSet", an.label_set().get("set"))
    M.raw("EvalWhere", (rf"the {texnum(num(n_notes))} real\_dev notes (in-sample dev dry run)" if inp.draft
                        else rf"the {texnum(num(n_notes))} real\_test notes"))
    st = fa.get("settings") or {}
    M.num("BootN", num(st.get("n_boot")))
    M.num("BootSeed", st.get("seed"))
    M.num("PrimaryLevel", FR.level_pct(st.get("primary_level")))
    M.num("SecondaryLevel", f"{100 * st['secondary_level']:.0f}%" if st.get("secondary_level") else None)
    M.num("NPrimary", st.get("n_primary"))


def sec_datasets(M: Macros, inp: Inputs) -> None:
    M.section("datasets (dataset_summary.json, mtsamples_stats.json, real80_notes_meta.jsonl)")
    d = inp.get("dataset") or {}
    syn = d.get("synthetic") or {}
    names = {"train": "Train", "dev": "Dev", "test_id": "TestId", "test_ood_generator": "TestGen",
             "test_ood_specialty": "TestSpec"}
    tot_n = tot_s = 0
    for sp, k in names.items():
        r = syn.get(sp) or {}
        if r:
            tot_n, tot_s = tot_n + r["notes"], tot_s + r["statements"]
        M.num(f"Syn{k}Notes", num(r.get("notes")))
        M.num(f"Syn{k}Statements", num(r.get("statements")))
        M.num(f"Syn{k}Critical", num(r.get("critical")))
        M.num(f"Syn{k}CriticalPct", pct(r["critical"] / r["statements"]) if r else None)
    M.num("SynNotes", num(tot_n) if syn else None)
    M.num("SynStatements", num(tot_s) if syn else None)
    silver = d.get("real_silver") or {}
    rd, rt = silver.get("real_dev") or {}, silver.get("real_test") or {}
    pdev = dig(d, "real_panel_dev", "real_dev") or {}
    M.num("RealDevNotes", num(rd.get("notes")))
    M.num("RealDevStatements", num(rd.get("statements")))
    M.num("RealDevCritical", num(pdev.get("critical")))
    M.num("RealDevCriticalPct", pct(pdev["critical"] / pdev["statements"]) if pdev else None)
    M.num("RealDevCriticalSilver", num(rd.get("critical")))
    M.num("RealTestNotes", num(rt.get("notes")))
    M.num("RealTestStatements", num(rt.get("statements")))
    M.num("RealStatements", num((rd.get("statements") or 0) + (rt.get("statements") or 0)) if rd and rt else None)
    tl = dig(inp.fa, "inputs", "labels", "test", "splits", "real_test") if inp.final else None
    M.raw("RealTestCritical", texnum(num(tl.get("n_critical"))) if tl else "pending")
    M.raw("RealTestCriticalPct", texnum(pct(tl["n_critical"] / tl["n_statements"])) if tl else "pending")
    m = inp.get("mtsamples") or {}
    for k, key in (("MtsRows", "csv_rows"), ("MtsWithText", "rows_with_text"), ("MtsUnique", "unique_transcriptions"),
                   ("MtsConsultLike", "consult_like"), ("MtsWithPlan", "consult_like_with_plan"),
                   ("MtsCandidates", "candidates")):
        M.num(k, num(m.get(key)))
    meta = inp.get("real_meta") or []
    c = {k: collections.Counter(r.get(k) for r in meta) for k in ("split", "screen_include", "note_kind", "setting",
                                                                     "specialty_group")}
    M.num("RealSelected", num(len(meta)) if meta else None)
    for k, (field_, val) in {"RealYes": ("screen_include", "yes"), "RealMaybe": ("screen_include", "maybe"),
                             "RealConsults": ("note_kind", "specialist_consult"), "RealHP": ("note_kind", "admission_hp"),
                             "RealInpatient": ("setting", "inpatient"), "RealED": ("setting", "ed"),
                             "RealUnclear": ("setting", "unclear"), "RealCoreSpec": ("specialty_group", "core"),
                             "RealHeldoutSpec": ("specialty_group", "heldout"),
                             "RealOtherSpec": ("specialty_group", "other")}.items():
        M.num(k, num(c[field_].get(val, 0)) if meta else None)
    # data table rows, grouped by source: split, notes, statements, CRITICAL (share), use
    rows = []
    label = {"train": "train", "dev": "dev", "test_id": "test: unseen archetypes",
             "test_ood_generator": "test: held-out writer", "test_ood_specialty": "test: held-out specialties"}
    use = {"train": "training", "dev": "checkpoints, thresholds", "test_id": "in-distribution test",
           "test_ood_generator": "generator shift", "test_ood_specialty": "specialty shift"}
    if syn:
        rows.append(r"\multicolumn{5}{@{}l}{\emph{Synthetic notes (labels planted by construction)}} \\")
    for sp in names:
        r = syn.get(sp)
        if r:
            rows.append(row([r"\quad " + tex(label[sp]), texnum(num(r["notes"])), texnum(num(r["statements"])),
                             texnum(f"{num(r['critical'])} ({pct(r['critical'] / r['statements'])})"), tex(use[sp])]))
    if rd or rt:
        rows.append(r"\multicolumn{5}{@{}l}{\emph{Real MTSamples notes (labels by the AI panel)}} \\")
    if rd:
        crit = (f"{num(pdev['critical'])} ({pct(pdev['critical'] / pdev['statements'])})" if pdev else "—")
        rows.append(row([r"\quad real\_dev", texnum(num(rd["notes"])), texnum(num(rd["statements"])), texnum(crit),
                         "thresholds, choices, errors"]))
    if rt:
        crit = (texnum(f"{num(tl['n_critical'])} ({pct(tl['n_critical'] / tl['n_statements'])})") if tl
                else "after the freeze")
        rows.append(row([r"\quad real\_test", texnum(num(rt["notes"])), texnum(num(rt["statements"])), crit,
                         "registered analysis"]))
    M.raw("DatasetRows", "\n".join(rows) if rows else pending_row(5))


def sec_generation(M: Macros, inp: Inputs) -> None:
    M.section("knowledge base, synthetic generation v1 and its QA (configs/kb, plan/finalize_summary.json, QA summary)")
    kbs = [k for k in inp.kb.values() if isinstance(k, dict)]
    arch = [a for k in kbs for a in k.get("archetypes") or []]
    M.num("KBSpecialties", num(len(kbs)) if kbs else None)
    M.num("KBArchetypes", num(len(arch)) if kbs else None)
    M.num("KBCriticalFacts", num(sum(len(a.get("critical") or []) for a in arch)) if kbs else None)
    M.num("KBLookalikeFacts", num(sum(len(a.get("distractors") or []) for a in arch)) if kbs else None)
    corr = inp.get("kb_corrections") or []
    M.num("KBRelabelled", num(sum(str(r.get("action", "")).startswith("relabel") for r in corr)) if corr else None)
    pl, fz = inp.get("plan_v1") or {}, inp.get("finalize_v1") or {}
    o, bg, gens = fz.get("overall") or {}, fz.get("by_generator") or {}, pl.get("by_generator") or {}
    M.num("GenPlanned", num(pl.get("n_scenarios")))
    M.num("GenKept", num(o.get("keep")))
    M.num("GenKeptPct", pct(o["keep"] / pl["n_scenarios"]) if o.get("keep") and pl.get("n_scenarios") else None)
    for k, key in (("GenExclValidation", "excluded:validation"), ("GenExclPfour", "excluded:kb_correction:P4"),
                   ("GenExclPeight", "excluded:kb_correction:P8"), ("GenExclUnplanted", "excluded:unplanted_critical"),
                   ("GenRepairedSentences", "deleted_sentences"), ("GenRepairedNotes", "repaired_notes"),
                   ("GenRetyped", "relabelled_inpatient_plan"), ("GenRelabelledStatements", "kb_relabelled_statements"),
                   ("GenRelabelledNotes", "kb_relabelled_notes"), ("GenFlaggedItems", "audit_binary_disagreement_items"),
                   ("GenFlaggedNotes", "flag:audit_binary_disagreement")):
        M.num(k, num(o.get(key)))
    for g, k in (("gemma-4-26b-a4b", "Gemma"), ("gpt-oss-120b", "Gptoss"), ("qwen3.6-35b-a3b", "Qwen")):
        M.num(f"GenPlanned{k}", num(gens.get(g)))
        M.num(f"GenKept{k}", num((bg.get(g) or {}).get("keep")))
    q = inp.get("qa") or {}
    M.num("QANotes", num(q.get("n_notes")))
    M.num("QAStatements", num(q.get("n_statements")))
    M.num("QALabelErrors", num(q.get("dataset_label_errors")))
    M.num("QALabelErrorRate", pct(q.get("label_error_rate"), 2))
    lo_hi = q.get("label_error_rate_ci95")
    M.num("QALabelErrorCI", f"[{pct(lo_hi[0])}, {pct(lo_hi[1])}]" if lo_hi else None)
    M.num("QAPlantedItems", num(q.get("planted_items")))
    M.num("QAPlantedErrors", num(q.get("planted_item_errors")))
    M.num("QATypeErrors", num(q.get("type_label_errors")))
    M.num("QATypeErrorRate", pct(q.get("type_error_rate")))
    lo_hi = q.get("type_error_rate_ci95")
    M.num("QATypeErrorCI", f"[{pct(lo_hi[0])}, {pct(lo_hi[1])}]" if lo_hi else None)
    M.num("QARealism", f2(q.get("realism_mean")))
    M.num("QAClinicalErrorNotes", num(q.get("clinical_error_notes")))
    M.num("QAContradictionNotes", num(q.get("contradiction_notes")))


def sec_eda(M: Macros, inp: Inputs) -> None:
    M.section("midterm EDA (reports/eda/eda_stats.json): synthetic-vs-real gap; dev-only rule baseline (silver labels)")
    e = inp.get("eda") or {}
    c2 = dig(e, "realism", "c2st") or {}
    M.num("EdaCtwostAUC", f2(dig(c2, "note_tfidf_vs_real80", "auc")))
    M.num("EdaCtwostPlanAUC", f2(dig(c2, "plan_statements_tfidf_vs_real80", "auc")))
    ln = dig(e, "realism", "length") or {}
    M.num("EdaSynMedianWords", f"{dig(ln, 'synthetic', 'median'):.0f}" if dig(ln, "synthetic", "median") is not None else None)
    rm = dig(ln, "real (80 annotated)", "median")
    M.num("EdaRealMedianWords", f"{rm:.0f}" if rm is not None else None)
    ipc = dig(e, "bias_balance", "inpatient_plan_per_critical") or {}
    M.num("EdaSynIPperCrit", f2(ipc.get("synthetic")))
    M.num("EdaRealDevIPperCrit", f2(ipc.get("real_dev")))
    cw = dig(e, "leakage", "cue_words") or {}
    M.num("EdaSynCueRate", pct(dig(cw, "synthetic", "post_discharge_cue_share_of_critical"), 0))
    M.num("EdaRealDevCueRate", pct(dig(cw, "real_dev", "post_discharge_cue_share_of_critical"), 0))
    r1 = next((r for r in dig(e, "difficulty", "overall", default=[]) or []
               if r.get("model") == "rules_section" and r.get("split") == "real_dev"), {})
    M.num("RoneRecallDevSilver", pct(r1.get("recall"), 0) if r1 else None)
    M.num("RonePrecisionDevSilver", pct(r1.get("precision"), 0) if r1 else None)
    M.num("RoneFPNoteDevSilver", f2(r1.get("fp_per_note")) if r1 else None)


def sec_panel(M: Macros, inp: Inputs) -> None:
    M.section("AI judge panel (data/synthetic/panel_validation/final, data/real/panel/{dev,test}/final: stats.json)")
    P = {"syn": inp.get("panel_syn"), "dev": inp.get("panel_dev"), "test": inp.panel_test if inp.final else None}
    for k, K in PHASES:
        s = P.get(k) or {}
        r0, res, de = s.get("round0") or {}, s.get("resolution") or {}, s.get("deliberation") or {}
        per = res.get("resolved_by_consensus_per_round") or {}
        fb = res.get("fallback") or {}
        fin = dig(s, "reference", "final") or {}
        c = fin.get("critical") or {}
        M.num(f"PanelNotes{K}", num(s.get("n_notes")))
        M.num(f"PanelStatements{K}", num(s.get("n_statements")))
        M.num(f"PanelKappa{K}", f3(r0.get("fleiss_kappa_6way")))
        M.num(f"PanelKappaBin{K}", f3(r0.get("fleiss_kappa_binary")))
        M.num(f"PanelUnanimous{K}", pct(dig(r0, "unanimous_6way", "rate")))
        M.num(f"PanelUnanimousBin{K}", F.pct_label(dig(r0, "unanimous_binary", "rate")) if s else None)
        M.num(f"PanelUnanimousBinN{K}", num(dig(r0, "unanimous_binary", "n")))
        M.num(f"PanelDisputed{K}", num(res.get("disputed_after_round0")))
        for i, w in ((1, "one"), (2, "two"), (3, "three")):
            v = per.get(str(i), per.get(i, 0)) if s else None
            M.num(f"PanelCons{w.capitalize()}{K}", num(v))
        M.num(f"PanelFallback{K}", num(fb.get("majority", 0) + fb.get("majority_tiebreak", 0)) if s else None)
        M.num(f"PanelChanged{K}", num(de.get("changed_by_deliberation")))
        M.num(f"PanelChangedBin{K}", num(de.get("binary_changed")))
        M.num(f"PanelMinorityWon{K}", num(de.get("minority_view_won")))
        M.num(f"PanelRefCritical{K}", num(c.get("reference_critical")))
        M.num(f"PanelPanelCritical{K}", num(c.get("panel_critical")))
        M.num(f"PanelRecall{K}", f3(c.get("recall")))
        M.num(f"PanelPrecision{K}", f3(c.get("precision")))
        M.num(f"PanelFone{K}", f3(c.get("f1")))
        M.num(f"PanelKappaRefBin{K}", f3(fin.get("kappa_binary")))
        M.num(f"PanelKappaRefSix{K}", f3(fin.get("kappa_6way")))
        # agreement with the reference on the statements that went to deliberation: final labels vs round-0 majority
        for which, wk in (("final_on_deliberated", "Final"), ("r0_majority_on_deliberated", "Rzero")):
            d = dig(s, "reference", which) or {}
            M.num(f"PanelDelib{wk}Six{K}", pct(d.get("accuracy_6way")))
            M.num(f"PanelDelib{wk}Bin{K}", F.pct_label(d.get("accuracy_binary")) if d else None)
        M.num(f"PanelDelibN{K}", num(dig(s, "reference", "final_on_deliberated", "n")))
        for which, wk in (("final_on_deliberated", "Final"), ("r0_majority_on_deliberated", "Rzero")):
            mat = dig(s, "reference", which, "confusion", "matrix")
            labs = dig(s, "reference", which, "confusion", "labels") or []
            six = sum(mat[i][i] for i in range(len(mat))) if mat else None
            ci = labs.index("CRITICAL") if "CRITICAL" in labs else None
            binary = (sum(sum(r) for r in mat) - sum(mat[ci][j] for j in range(len(mat)) if j != ci)
                      - sum(mat[i][ci] for i in range(len(mat)) if i != ci)) if mat and ci is not None else None
            M.num(f"PanelDelib{wk}SixRight{K}", num(six))     # right six-way labels among the deliberated statements
            M.num(f"PanelDelib{wk}BinRight{K}", num(binary))
    # final real_dev label counts (column sums of the panel-vs-silver confusion matrix)
    conf = dig(P.get("dev") or {}, "reference", "final", "confusion") or {}
    counts = {}
    if conf.get("labels") and conf.get("matrix"):
        for j, lab in enumerate(conf["labels"]):
            counts[lab] = sum(r[j] for r in conf["matrix"])
    for lab, k in (("CRITICAL", "Critical"), ("INPATIENT_PLAN", "InpatientPlan"), ("HISTORY", "History"),
                   ("DONE_INPATIENT", "DoneInpatient"), ("RULED_OUT", "RuledOut"), ("OTHER", "Other")):
        M.num(f"DevPanel{k}", num(counts.get(lab)) if counts else None)
    # table rows: round-0 agreement and resolution; agreement with the reference labels
    phase = {"syn": "Synthetic check", "dev": "real\\_dev (frozen)", "test": "real\\_test"}
    rows, refrows = [], []
    for k, K in PHASES:
        s = P.get(k)
        if not s:
            if k == "test":
                rows.append(row([phase[k], r"\multicolumn{6}{l}{\emph{labelled only after the systems freeze; "
                                           r"statistics follow with the registered analysis}}"]))
            continue
        d = M.defs
        rows.append(row([phase[k], f"{d[f'PanelNotes{K}']} / {d[f'PanelStatements{K}']}",
                         f"{d[f'PanelKappa{K}']} / {d[f'PanelKappaBin{K}']}", d[f"PanelUnanimous{K}"],
                         f"{d[f'PanelDisputed{K}']} $\\rightarrow$ {d[f'PanelConsOne{K}']} / {d[f'PanelConsTwo{K}']} / "
                         f"{d[f'PanelConsThree{K}']}", d[f"PanelFallback{K}"],
                         f"{d[f'PanelChanged{K}']} ({d[f'PanelChangedBin{K}']})"]))
        ref = dig(s, "reference", "name")
        refname = {"dataset": "construction labels", "silver": "silver (LLM, not gold)"}.get(ref, tex(ref or "?"))
        refrows.append(row([phase[k], refname, f"{d[f'PanelRefCritical{K}']} / {d[f'PanelPanelCritical{K}']}",
                            d[f"PanelRecall{K}"], d[f"PanelPrecision{K}"], d[f"PanelKappaRefBin{K}"],
                            d[f"PanelKappaRefSix{K}"]]))
    M.raw("PanelRoundRows", "\n".join(rows) if rows else pending_row(7))
    M.raw("PanelRefRows", "\n".join(refrows) if refrows else pending_row(7))


def sec_showcase(M: Macros, inp: Inputs) -> None:
    M.section("deliberation showcase (results/final/showcase/panel_deliberation_showcase.json; real_dev, no id, no text)")
    sc = inp.get("showcase") or {}
    rounds = sc.get("rounds") or []
    judges = list(F.JUDGES)
    rows = []
    for j in judges:
        cells = [tex(F.ROLE_TITLES.get(j, j))]
        for rd in rounds:
            v = (rd.get("votes") or {}).get(j, "")
            cells.append(r"\textsc{crit}" if v.startswith("CRITICAL") else
                         r"\textsc{ip}" if v == "INPATIENT_PLAN" else tex(v.lower().replace("_", " ")) or DASH)
        rows.append(row(cells))
    M.raw("ShowcaseVoteRows", "\n".join(rows) if rounds else pending_row(5))
    crit = [sum(str(v).startswith("CRITICAL") for v in (rd.get("votes") or {}).values()) for rd in rounds]
    n = [len(rd.get("votes") or {}) for rd in rounds]
    M.num("ShowcaseRounds", num((sc.get("outcome") or {}).get("rounds")))
    M.num("ShowcaseMinority", f"{crit[0]} of {n[0]}" if rounds else None)
    M.raw("ShowcaseCriticalPerRound", ", ".join(f"{texnum(c)}" for c in crit) if rounds else DASH)
    M.text("ShowcaseRoundZeroMajority", (sc.get("round0_majority") or "").replace("_", " ").lower() or None)
    M.text("ShowcaseSilver", (sc.get("silver_label") or "").replace("_", " ").lower() or None)
    o = sc.get("outcome") or {}
    M.text("ShowcaseOutcome", f"{o.get('label')}/{o.get('subtype')}" if o.get("subtype") else o.get("label"))
    M.text("ShowcasePhase", sc.get("phase"))


def _v2_value(acc: dict | None, cid: str, fmt) -> tuple[str, bool | None]:
    c = next((c for c in (acc or {}).get("criteria") or [] if c.get("id") == cid), None)
    if not c or c.get("v2") is None:
        return "pending", None
    v = texnum(fmt(c["v2"]))
    if cid == "C5" and c.get("v1") is not None:
        if c.get("v1_minus_v2") is not None:
            v += " " + texnum(f"vs v1 {fmt(c['v1'])} ({c['v1_minus_v2']:+.3f})")
    return v, c.get("pass")


def sec_v2(M: Macros, inp: Inputs) -> None:
    M.section("data v2 acceptance (data/synthetic/v2_pilot1/acceptance_pilot.json, data/synthetic/v2/acceptance*.json)")
    p1, p2, full = inp.get("v2_pilot1"), inp.get("v2_pilot2"), inp.get("v2_full")
    base = full or p1 or p2 or {}
    fmt = {"C1": pct, "C2": pct, "C3": lambda x: f"{x:.2f}", "C4": lambda x: f"{x:.0f}", "C5": lambda x: f"{x:.3f}",
           "C6": pct}
    rv = dig(base, "values", "real") or {}
    rs = rv.get("real_dev_silver_labels") or {}
    real = {"C1": pct(dig(rs, "post_discharge_cue_on_critical", "rate")),
            "C2": pct(dig(rs, "inpatient_cue_on_inpatient_plan", "rate")),
            "C3": f"{dig(rs, 'inpatient_plan_per_critical_all', 'value', default=0):.2f}" if rs else "—",
            "C4": (f"{dig(rv, 'length_real_dev_plus_pool', 'median', default=0):.0f}" if rv else "—"),
            "C5": "—", "C6": "—"}
    thr = {"C1": r"$\leq$ 15\%", "C2": r"$\leq$ 20\%", "C3": r"$\geq$ 1.2", "C4": r"$\geq$ 450", "C5": r"drop $\geq$ 0.02",
           "C6": r"$\leq$ 7.7\%"}
    short = {"C1": "explicit post-discharge cue rate on CRITICAL", "C2": "in-hospital cue rate on INPATIENT\\_PLAN",
             "C3": "planted INPATIENT\\_PLAN per CRITICAL", "C4": "median note length (words)",
             "C5": "plan-section C2ST AUC (real vs synthetic)", "C6": "audit disagreement on planted CRITICAL"}
    rows = []
    for c in base.get("criteria") or []:
        cid = c["id"]
        v1 = next((x for x in (full or base).get("criteria") or [] if x["id"] == cid), c).get("v1")
        cells = [cid, short.get(cid, tex(c.get("criterion", ""))), thr.get(cid, ""),
                 texnum(fmt[cid](v1)) if v1 is not None else DASH, texnum(real[cid])]
        for acc in (p1, p2):
            v, ok = _v2_value(acc, cid, fmt[cid])
            cells.append(v + (r" \textsc{pass}" if ok else r" \textbf{FAIL}" if ok is False else ""))
        rows.append(row(cells))
    M.raw("VtwoRows", "\n".join(rows) if rows else pending_row(7))
    for acc, k in ((p1, "PilotOne"), (p2, "PilotTwo")):
        c5 = next((c for c in (acc or {}).get("criteria") or [] if c.get("id") == "C5"), {})
        M.num(f"VtwoCfiveDrop{k}", f"{c5['v1_minus_v2']:+.3f}" if c5.get("v1_minus_v2") is not None else None)
        M.num(f"VtwoCfiveVone{k}", f"{c5['v1']:.3f}" if c5.get("v1") is not None else None)
        M.num(f"VtwoCfiveVtwo{k}", f"{c5['v2']:.3f}" if c5.get("v2") is not None else None)
        st = (acc or {}).get("v2_status") or {}
        M.num(f"VtwoGenerated{k}", num(st.get("generated")))
        M.num(f"VtwoKept{k}", num(dig(acc, "values", "v2", "n_notes")))
        M.num(f"VtwoMet{k}", num(sum(bool(c.get("pass")) for c in (acc or {}).get("criteria") or [])) if acc else None)
    st = (p2 or p1 or {}).get("v2_status") or {}
    M.num("VtwoPlanned", num(st.get("planned")))
    dec = (full or {}).get("decision") or {}
    M.text("VtwoDecision", str(dec.get("result", "")).lower() or None)
    M.num("VtwoMet", num(dec.get("met")))
    M.num("VtwoOf", num(dec.get("of")))
    M.text("VtwoFailed", ", ".join(dec.get("failed") or []) or None)
    for cid, k in (("C1", "Cone"), ("C2", "Ctwo"), ("C3", "Cthree"), ("C4", "Cfour"), ("C6", "Csix")):
        c = next((x for x in (full or base).get("criteria") or [] if x.get("id") == cid), {})
        M.num(f"Vtwo{k}Vone", fmt[cid](c["v1"]) if c.get("v1") is not None else None)
        M.num(f"Vtwo{k}Real", real[cid] if real[cid] != "—" else None)
    M.num("VtwoRealDevMedianWords", f"{dig(rv, 'length_real_dev', 'median'):.0f}" if dig(rv, "length_real_dev", "median")
          is not None else None)
    M.num("VtwoPoolMedianWords", f"{dig(rv, 'length_pool', 'median'):.0f}" if dig(rv, "length_pool", "median") is not None
          else None)


def sec_pool(M: Macros, inp: Inputs) -> None:
    M.section("unlabelled pool and teacher of experiment D (data/real/distill/{pool_manifest,teacher_summary}.json)")
    p = (inp.get("pool") or {}).get("counts") or {}
    chk = (inp.get("pool") or {}).get("annotated_id_check") or {}
    for k, key in (("PoolStart", "start"), ("PoolAfterOutpatient", "after_exclude_outpatient"),
                   ("PoolAfterSettings", "after_exclude_screened_settings"), ("PoolAfterCategories", "after_exclude_categories"),
                   ("PoolNearDup", "near_duplicates_dropped"), ("PoolNotes", "kept_notes"), ("PoolStatements", "statements")):
        M.num(k, num(p.get(key)))
    M.num("PoolMaxJaccard", chk.get("max_jaccard_kept_to_annotated"))
    t = inp.get("teacher") or {}
    M.num("TeacherPositives", num(t.get("positives")))
    M.num("TeacherPositiveRate", pct(t.get("positive_rate")))
    M.num("TeacherNotesWithoutPositive", num(dig(t, "positives_per_note", "notes_without_positive")))
    M.num("TeacherParseFailures", num(dig(t, "teacher", "parse_failures")))


def sec_trainsets(M: Macros, inp: Inputs) -> None:
    M.section("realized training sets (results/experiment_logs/*.json, seed 13)")
    g = inp.get
    M.num("LoraTrainExamples", num(dig(g("log_lora"), "n_train_examples")))
    M.num("LoraIters", num(dig(g("log_lora"), "iters")))
    M.num("LoraValid", num(dig(g("log_lora"), "n_valid")))
    M.num("LoraToneIters", num(dig(g("log_lora_t1"), "iters")))
    M.num("LoraTtwoExamples", num(dig(g("log_lora_t2"), "n_train_examples")))
    M.num("LoraTtwoIters", num(dig(g("log_lora_t2"), "iters")))
    M.num("LArmBertN", num(dig(g("log_bert_lwith"), "n_train")))
    M.num("LArmBertPos", num(dig(g("log_bert_lwith"), "n_pos")))
    pr = dig(g("log_bert_lwith"), "train_set", "final", "prior")
    M.num("LArmBertPrior", pct(pr) if pr is not None else None)
    M.num("PlantedLookalikes", num(dig(g("log_bert_lwith"), "train_set", "final", "n_planted_lookalike")))
    M.num("LArmLoraN", num(dig(g("log_lora_lwith"), "n_train_examples")))
    planted = dig(g("log_lora_lwith"), "train_set", "examples", "n_planted_lookalike")
    for k, log in (("LArmLora", "log_lora_lwith"), ("LoraTrain", "log_lora")):    # v1 LoRA keeps every planted look-alike
        n, pos = dig(g(log), "n_train_examples"), dig(g(log), "n_pos")
        neg = n - pos if n is not None and pos is not None else None
        M.num(k + "Neg", num(neg))
        M.num(k + "LookalikeShare", pct(planted / neg, 0) if planted is not None and neg else None)
    M.num("LArmLoraLookalikes", num(planted))
    M.num("LArmLoraIters", num(dig(g("log_lora_lwith"), "iters")))
    M.num("RArmN", num(dig(g("log_bert_r1"), "n_train")))
    M.num("RArmPos", num(dig(g("log_bert_r1"), "n_pos")))
    M.num("RDropped", num(dig(g("log_bert_r1"), "train_set", "filter", "n_dropped")))
    M.num("SFoldOneReal", num(dig(g("log_bert_s1"), "real_fold", "n_rows")))
    M.num("SFoldTwoReal", num(dig(g("log_bert_s2"), "real_fold", "n_rows")))
    M.num("BertDTrain", num(dig(g("log_bert_d"), "n_train")))
    M.num("LoraDExamples", num(dig(g("log_lora_d"), "n_train_examples")))


def sec_invariance(M: Macros, inp: Inputs) -> None:
    M.section("LoRA scoring fix: batch 16 vs 1 (results/experiment_logs/invariance_{bf16,fp32}.json)")
    b, f = inp.get("inv_bf16") or {}, inp.get("inv_fp32") or {}
    M.num("InvStatements", num(dig(b, "statements", "n")))
    M.num("InvBfMax", FR.g3(dig(b, "batch_16_vs_1", "max_abs_dp")))
    M.num("InvFpMax", FR.g3(dig(f, "batch_16_vs_1", "max_abs_dp")))
    M.num("InvBfSpeed", dig(b, "seconds_per_100_statements", "batch_16"))
    M.num("InvFpSpeed", dig(f, "seconds_per_100_statements", "batch_16"))


def _sys_macros(M: Macros, an: FR.A, prefix: str, n: str) -> None:
    k = prefix + syskey(n)
    avail = an.available(n)
    m = an.op(n) if avail else None
    syn = an.op(n, "synthetic") if avail else None
    m = m or {}
    c = m.get("ci95") or {}
    fbt = m.get("fp_by_type") or {}
    M.text(k + "Name", pname(an, n))
    M.text(k + "Short", pshort(an, n))
    M.num(k + "Ftwo", f3(m.get("f2")))
    M.num(k + "FtwoCI", ci(c.get("f2")) or None)
    M.num(k + "Recall", f3(m.get("recall")))
    M.num(k + "RecallCI", ci(c.get("recall")) or None)
    M.num(k + "Precision", f3(m.get("precision")))
    M.num(k + "PrecisionCI", ci(c.get("precision")) or None)
    M.num(k + "Fone", f3(m.get("f1")))
    M.num(k + "Fthree", f3(m.get("f3")))
    M.num(k + "FPNote", f2(m.get("fp_per_note")))
    M.num(k + "FP", num(m.get("fp")))
    M.num(k + "TP", num(m.get("tp")))
    M.num(k + "FN", num(m.get("fn")))
    flags = m.get("n_pred_critical")
    if flags is None and m.get("tp") is not None and m.get("fp") is not None:
        flags = m["tp"] + m["fp"]
    M.num(k + "Flags", num(flags))
    M.num(k + "NCritical", num(m.get("n_critical")))
    M.num(k + "Misses", f"{num(m.get('fn'))} of {num(m.get('n_critical'))}" if m else None)
    M.num(k + "Capture", f"{num(m.get('n_notes_complete'))} of {num(m.get('n_notes_with_critical'))}" if m else None)
    M.num(k + "PRAUC", f3(an.pr_auc(n)) if avail else None)
    M.num(k + "FtwoSyn", f3((syn or {}).get("f2")))
    M.num(k + "RecallSyn", f3((syn or {}).get("recall")))
    M.num(k + "PrecisionSyn", f3((syn or {}).get("precision")))
    M.num(k + "FPNoteSyn", f2((syn or {}).get("fp_per_note")))
    M.num(k + "FPInpatientPlan", num((fbt.get("INPATIENT_PLAN") or {}).get("fp")))
    M.num(k + "FPOther", num((fbt.get("OTHER") or {}).get("fp")))
    M.num(k + "FPHistory", num((fbt.get("HISTORY") or {}).get("fp")))
    M.num(k + "FPDoneInpatient", num((fbt.get("DONE_INPATIENT") or {}).get("fp")))
    M.num(k + "FPRuledOut", num((fbt.get("RULED_OUT") or {}).get("fp")))
    ip, nn = (fbt.get("INPATIENT_PLAN") or {}).get("fp"), m.get("n_notes")
    M.num(k + "FPInpatientPlanNote", f2(ip / nn) if ip is not None and nn else None)
    rbs = m.get("recall_by_subtype") or {}
    for st, sk in SUBKEY.items():
        r = rbs.get(st) or {}
        M.num(f"{k}Sub{sk}TP", num(r.get("tp")))
        M.num(f"{k}Sub{sk}N", num(r.get("n")))
        M.num(f"{k}Sub{sk}Recall", f2(r["tp"] / r["n"]) if r.get("n") else None)
    for suffix, which in (("Threshold", "real_dev"), ("ThresholdSyn", "synthetic_dev")):   # as results/final/summary.md
        thr = (an.sysd(n).get("thresholds") or {}).get(which) if avail else None
        M.num(k + suffix, f"{thr:.4g}" if isinstance(thr, float) else None)
    M.num(k + "MissPct", pct(m["fn"] / m["n_critical"], 0) if m.get("n_critical") else None)


def _fp_rows(an: FR.A, names) -> str:
    out = []
    for n in names:
        m = an.op(n)
        fbt = m.get("fp_by_type") or {}
        out.append(row([tex(pshort(an, n)), texnum(num(m.get("fp")))]
                       + [texnum(f"{num((fbt.get(t) or {}).get('fp'))} / {num((fbt.get(t) or {}).get('n'))}")
                          for t in LOOKALIKE_COLS]
                       + [texnum(f"{num(m.get('fn'))} / {num(m.get('n_critical'))}")]))
    return "\n".join(out)


def _subtype_rows(an: FR.A, names) -> str:
    out = []
    for n in names:
        m = an.op(n)
        rbs = m.get("recall_by_subtype") or {}
        out.append(row([tex(pshort(an, n))]
                       + [texnum(f"{num((rbs.get(s) or {}).get('tp'))} / {num((rbs.get(s) or {}).get('n'))}")
                          for s in FR.SUBTYPES]
                       + [texnum(f"{num(m.get('n_notes_complete'))} / {num(m.get('n_notes_with_critical'))}")]))
    return "\n".join(out)


def _main_row(an: FR.A, n: str, best: str | None, base: str) -> str:
    m = an.op(n)
    syn = an.op(n, "synthetic")
    c = m.get("ci95") or {}
    name = tex(pname(an, n)) + (r"$^\dagger$" if n == base else "")
    f2v = texnum(f3(m.get("f2")))
    if n == best:
        f2v = rf"\textbf{{{f2v}}}"
    return row([name, f"{f2v} {texnum(ci(c.get('f2')))}", texnum(f3(m.get("recall"))), texnum(f3(m.get("precision"))),
                texnum(f2(m.get("fp_per_note"))), texnum(f3(an.pr_auc(n))), texnum(f3((syn or {}).get("f2")) if syn else "—")])


def _other_systems(an: FR.A, heads: list[str]) -> tuple[list[str], list[tuple[str, str]], list[str]]:
    """The README's 'every other system' list: configured order, duplicates of a shown system and unavailable ones apart."""
    seen = {an.key(n): n for n in heads}
    others, dup, unavailable = [], [], []
    for n in list(F.ORDER) + [n for n in an.systems if n not in F.ORDER]:
        if n not in an.systems or n in heads or n in others:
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
    return others, dup, unavailable


def _cmp_cells(r: dict, key: str = "ci95") -> dict:
    res = r.get("result") or {}
    d = res.get("delta") or {}

    def dl(metric):
        x = d.get(metric) or {}
        return texnum(f"{s3(x.get('value'))} {ci(x.get(key) or x.get('ci95'), True)}".strip())

    pa = r.get("pr_auc") or (r.get("reported_next_to_it") or {}).get("pr_auc")
    pas = (texnum(f"{s3(dig(pa, 'delta_pr_auc', 'value'))} {ci(dig(pa, 'delta_pr_auc', 'ci95'), True)}".strip())
           if pa else DASH)
    return {"fa": texnum(f3((res.get("a") or {}).get("f2"))), "fb": texnum(f3((res.get("b") or {}).get("f2"))),
            "f2": dl("f2"), "recall": dl("recall"), "precision": dl("precision"), "prauc": pas}


def sec_results(M: Macros, inp: Inputs) -> None:
    an = view(inp.fa, comparator(inp))
    base = comparator(inp)
    M.section("every system on the evaluation split (final analysis or its dev dry run)")
    names = list(SYSKEY) + [n for n in an.systems if n not in SYSKEY]
    for n in names:
        _sys_macros(M, an, "", n)
    na = [n for n in an.systems if not an.available(n)]
    M.text("UnavailableSystems", ", ".join(listname(an, n) for n in na) if na else "none")
    M.section("headline: best F2, best trained, baseline (the README's and the deck's rule)")
    best, ours = an.best(), an.ours()
    for k, n in (("Best", best), ("Ours", ours), ("Baseline", base)):
        m = (an.op(n) or {}) if n else {}
        c = m.get("ci95") or {}
        M.text(k + "Name", pname(an, n) if n else None)
        M.text(k + "Short", pshort(an, n) if n else None)
        M.num(k + "Ftwo", f3(m.get("f2")))
        M.num(k + "FtwoCI", ci(c.get("f2")) or None)
        M.num(k + "Recall", f3(m.get("recall")))
        M.num(k + "Precision", f3(m.get("precision")))
        M.num(k + "FPNote", f2(m.get("fp_per_note")))
    M.raw("BestIsBaseline", "1" if best and best == base else "0")
    M.section("in-sample real_dev numbers of the final analysis (thresholds chosen on these notes) and their gap to real_test")
    dv = view({**an.fa, "evaluation_split": "real_dev"}, base)
    for n in ("lora_lookalikes_with", "lora_lookalikes_without", "bert_lookalikes_with", "bert_lookalikes_without"):
        m = (dv.op(n) or {}) if dv.available(n) else {}
        M.num(f"Rdev{syskey(n)}Ftwo", f3(m.get("f2")))
        M.num(f"Rdev{syskey(n)}Recall", f3(m.get("recall")))
    gaps, seen = {}, set()                            # distinct systems: identical prediction files counted once
    for n in an.systems:
        if not (an.available(n) and dv.available(n)) or (dv.op(n) or {}).get("f2") is None \
                or (an.op(n) or {}).get("f2") is None or an.key(n) in seen:
            continue
        seen.add(an.key(n))
        gaps[n] = dv.op(n)["f2"] - an.op(n)["f2"]
    below = [n for n, g in gaps.items() if g <= 0]
    M.num("DevGapN", num(len(gaps)) if gaps else None)
    M.num("DevGapAbove", num(len(gaps) - len(below)) if gaps else None)
    M.text("DevGapExceptions", ", ".join(listname(an, n) for n in below) if gaps else None)
    M.num("DevGapMedian", d2(statistics.median(gaps.values()), True) if gaps else None)
    for n in ("llama", "gptoss"):                     # no threshold: their real_dev F2 is not in-sample optimism
        m = (dv.op(n) or {}) if dv.available(n) else {}
        M.num(f"Rdev{syskey(n)}Ftwo", f3(m.get("f2")))
    # per-seed P1: each LoRA seed minus the untrained twin (unrounded F2, then rounded)
    twin = (an.op("lora_twin") or {}).get("f2") if an.available("lora_twin") else None
    for sd, w in (("13", "Thirteen"), ("14", "Fourteen"), ("15", "Fifteen")):
        m = (an.op(f"lora_s{sd}") or {}) if an.available(f"lora_s{sd}") else {}
        ok = m.get("f2") is not None and twin is not None
        M.num(f"PoneSeed{w}DeltaFtwo", s3(m["f2"] - twin) if ok else None)
    M.section("main table rows (headline systems, grouped, sorted by F2 within a group)")
    heads = sorted(an.headline(), key=lambda n: -an.op(n)["f2"])
    groups = {"Prompted": [n for n in heads if an.family(n) == "prompted"],
              "Trained": [n for n in heads if n in ("lora", "bert", "lora_twin")],
              "Arms": [n for n in heads if an.family(n) not in ("prompted",) and n not in ("lora", "bert", "lora_twin")]}
    for g, ns in groups.items():
        M.raw(f"MainRows{g}", "\n".join(_main_row(an, n, best, base) for n in ns) if ns else pending_row(7))
    others, dup, unavailable = _other_systems(an, heads)
    M.raw("OtherRows", "\n".join(_main_row(an, n, None, base) for n in others) if others else pending_row(7))
    M.text("DuplicateSystems", "; ".join(f"{pname(an, d)} = {pname(an, o)}" for d, o in dup) if dup else "none")
    M.raw("FPTypeRows", _fp_rows(an, heads) if heads else pending_row(8))
    M.raw("SubtypeRows", _subtype_rows(an, heads) if heads else pending_row(8))
    ref = an.op(heads[0]).get("fp_by_type") if heads else {}
    M.num("EvalInpatientPlanN", num((ref.get("INPATIENT_PLAN") or {}).get("n")) if ref else None)
    M.num("EvalOtherN", num((ref.get("OTHER") or {}).get("n")) if ref else None)
    # the README's false-alarm bullet, as one sentence
    shown = [n for n in ("lora", "bert", base) if an.available(n) and (an.op(n) or {}).get("fp_by_type")]
    if shown:
        tops = {n: max(FR.LOOKALIKES, key=lambda t: (an.op(n)["fp_by_type"].get(t) or {}).get("fp", 0)) for n in shown}
        same = len(set(tops.values())) == 1
        parts = [f"{pshort(an, n)} {num((an.op(n)['fp_by_type'].get(tops[n]) or {}).get('fp', 0))} of "
                 f"{num(an.op(n).get('fp', 0))}" + ("" if same else f" ({FR.TYPE_NAME[tops[n]]})") for n in shown]
        t0 = tops[shown[0]]
        n_t0 = (an.op(shown[0])["fp_by_type"].get(t0) or {}).get("n")
        joined = ", ".join(parts[:-1]) + (" and " if len(parts) > 1 else "") + parts[-1]
        sent = (f"The largest source of false alarms is {FR.TYPE_NAME[t0]}s ({num(n_t0)} of the {num(an.counts()[1])} "
                f"statements): {joined} false alarms." if same else f"The largest false-alarm type differs by system: "
                                                                    f"{joined} false alarms.")
        M.raw("FPSummarySentence", tex(sent))
        M.text("TopFPType", FR.TYPE_NAME[t0] + "s" if same else "mixed")
    else:
        M.raw("FPSummarySentence", "pending")
        M.raw("TopFPType", "pending")
    sec_primaries(M, an)
    sec_secondary(M, an)


def sec_primaries(M: Macros, an: FR.A) -> None:
    M.section("registered primary comparisons P1-P3 (98.33% intervals) and what is reported next to them")
    rows, nxt = [], []
    for pid in ("P1", "P2", "P3"):
        p = an.primary(pid) or {}
        K = mname(pid)
        ok = bool(p.get("available"))
        cells = _cmp_cells(p, "ci_primary") if ok else {}
        r = p.get("result") or {}
        M.text(K + "Question", FR.QUESTION.get(pid))
        M.text(K + "A", pshort(an, p["a"]) if ok else None)
        M.text(K + "B", pshort(an, p["b"]) if ok else None)
        M.num(K + "FtwoA", f3((r.get("a") or {}).get("f2")))
        M.num(K + "FtwoB", f3((r.get("b") or {}).get("f2")))
        for metric, mk in (("f2", "Ftwo"), ("recall", "Recall"), ("precision", "Precision")):
            v, c = FR.delta(p, metric) if ok else (None, None)
            M.num(f"{K}Delta{mk}", s3(v))
            M.num(f"{K}Delta{mk}CI", ci(c, True) or None)
        dec = direction(an, p, p["a"], p["b"]) if ok else "not available"
        M.text(K + "Decision", dec)
        M.text(K + "DecisionCode", p.get("decision"))
        rn = p.get("reported_next_to_it") or {}
        sd = dig(rn, "synthetic_dev_threshold", "delta", "f2") or {}
        M.num(K + "SynDeltaFtwo", s3(sd.get("value")))
        M.num(K + "SynDeltaFtwoCI", ci(sd.get("ci95"), True) or None)
        pa = rn.get("pr_auc") or {}
        M.num(K + "DeltaPRAUC", s3(dig(pa, "delta_pr_auc", "value")))
        M.num(K + "DeltaPRAUCCI", ci(dig(pa, "delta_pr_auc", "ci95"), True) or None)
        M.num(K + "PRAUCA", f3(pa.get("a_pr_auc")))
        M.num(K + "PRAUCB", f3(pa.get("b_pr_auc")))
        if ok:
            pair = (f"{'LoRA-Qwen' if str(p['a']).startswith('lora') else 'BERT'} with $-$ without look-alikes"
                    if p.get("a") in FR.DECISION_NAME else f"{tex(pshort(an, p['a']))} $-$ {tex(pshort(an, p['b']))}")
            rows.append(row([pid, pair, f"{cells['fa']} / {cells['fb']}", cells["f2"], rf"\textbf{{{tex(dec)}}}"]))
            syn_cell = texnum(f"{s3(sd.get('value'))} {ci(sd.get('ci95'), True)}".strip()) if sd else DASH
            nxt.append(row([pid, cells["recall"], cells["precision"], syn_cell, cells["prauc"]]))
        else:
            rows.append(row([pid, rf"\multicolumn{{4}}{{l}}{{\emph{{not available: {tex(p.get('reason') or 'no result')}}}}}"]))
    for pid in ("P1", "P2", "P3"):
        p = an.primary(pid) or {}
        a, b = (an.op(p["a"]) or {}, an.op(p["b"]) or {}) if p.get("available") else ({}, {})
        fa, fb = a.get("fp_per_note"), b.get("fp_per_note")
        M.num(mname(pid) + "FPNoteA", f2(fa))
        M.num(mname(pid) + "FPNoteB", f2(fb))
        M.num(mname(pid) + "FPNoteRatio", f"{fa / fb:.0f}" if fa is not None and fb else None)   # A's per B's, whole
    M.raw("PrimaryRows", "\n".join(rows))
    M.raw("PrimaryNextRows", "\n".join(nxt) if nxt else pending_row(5))
    # resolution of the primaries: half-widths of the dF2 intervals (what 60 notes can detect)
    hw = [(c[1] - c[0]) / 2 for c in (FR.delta(an.primary(pid) or {}, "f2")[1] for pid in ("P1", "P2", "P3"))
          if c and None not in c]
    M.num("PrimaryHalfWidthMin", d2(min(hw)) if hw else None)
    M.num("PrimaryHalfWidthMax", d2(max(hw)) if hw else None)
    M.num("PrimaryHalfWidthApprox", f"{statistics.median(hw):.1f}" if hw else None)
    ch = an.fa.get("primary_3_model_choice") or {}
    cands = ch.get("candidates") or {}
    M.text("PthreeModel", {"lora": "LoRA-Qwen", "bert": "BERT"}.get(ch.get("chosen"), ch.get("chosen")))
    M.num("PthreeLoraPRAUC", f3(dig(cands, "lora", "pr_auc_real_dev")))
    M.num("PthreeBertPRAUC", f3(dig(cands, "bert", "pr_auc_real_dev")))
    # sensitivity analyses
    sens = an.fa.get("sensitivity") or {}
    prim_dec = {p.get("id"): p.get("decision") for p in an.fa.get("primary") or [] if p.get("available")}
    agree, total = collections.Counter(), collections.Counter()
    f2_sens = {pid: [] for pid in ("P1", "P2", "P3")}      # (delta, decision) of the F2-based analyses
    decided = {"a_better": "A better", "b_better": "B better", "no_significant_difference": "no significant difference"}
    srows = []
    for key, variant, title in FR.SENS_ROWS:
        kind, _, name = key.partition(":")
        if kind == "labels":
            prims = ((sens.get("label_sets") or {}).get(name) or {}).get(variant) or []
        elif kind == "unanimous_r0":
            prims = (sens.get("unanimous_r0") or {}).get("primaries") or []
        else:
            prims = (((sens.get("d25_subsets") or {}).get("subsets") or {}).get(name) or {}).get("primaries") or []
        by_id = {p.get("id"): p for p in prims}
        for pid in ("P1", "P2", "P3"):
            p = by_id.get(pid) or {}
            ok = bool(p.get("available"))
            v, c = FR.delta(p, p.get("metric") or "f2") if ok else (None, None)
            K = f"Sens{mname(pid)}{SENSKEY.get((key, variant)) or mname(key, variant or '')}"
            M.num(K, s3(v))
            M.num(K + "CI", ci(c, True) or None)
            M.text(K + "Metric", p.get("metric") if ok else None)
            M.text(K + "Decision", decided.get(p.get("decision")) if ok else None)
            if ok and p.get("metric") == "f2" and v is not None:
                f2_sens[pid].append((v, p.get("decision")))
        if not prims:
            continue
        cells, metric, nn = {}, None, None
        for p in prims:
            pid = p.get("id")
            if not p.get("available"):
                cells[pid] = "n/a"
                continue
            metric = metric or p.get("metric")
            r = p.get("result") or {}
            nn = nn or f"{num(r.get('n_statements'))} ({num(r.get('n_critical'))})"
            v, c = FR.delta(p, p.get("metric") or "f2")
            code = {"a_better": "A", "b_better": "B", "no_significant_difference": "n.s."}.get(p.get("decision"), "?")
            cells[pid] = texnum(s3(v)) + f" {code}" + r"\newline " + texnum(ci(c, True))
            if p.get("metric") == "f2" and pid in prim_dec:
                total[pid] += 1
                agree[pid] += p.get("decision") == prim_dec[pid]
        srows.append(row([tex(title), tex(metric or "—"), texnum(nn or "—")] + [cells.get(pid, DASH) for pid in ("P1", "P2", "P3")]))
    M.raw("SensitivityRows", "\n".join(srows) if srows else pending_row(6))
    for pid in ("P1", "P2", "P3"):
        M.num(f"SensAgree{mname(pid)}", f"{agree[pid]} of {total[pid]}" if total[pid] else None)
        vals = [v for v, _ in f2_sens[pid]]
        K = f"Sens{mname(pid)}Ftwo"
        M.num(K + "N", num(len(vals)) if vals else None)
        M.num(K + "Positive", num(sum(v > 0 for v in vals)) if vals else None)
        M.num(K + "Negative", num(sum(v < 0 for v in vals)) if vals else None)
        M.num(K + "Min", s3(min(vals)) if vals else None)
        M.num(K + "Max", s3(max(vals)) if vals else None)
        M.num(K + "Significant", num(sum(d != "no_significant_difference" for _, d in f2_sens[pid])) if vals else None)
    # which registered decisions differ under the silver labels (thresholds re-chosen on them / real_dev thresholds kept)
    for variant, vk in (("thresholds_rechosen", "Rechosen"), ("thresholds_fixed", "Fixed")):
        prims = ((sens.get("label_sets") or {}).get("silver") or {}).get(variant) or []
        by_id = {p.get("id"): p for p in prims if p.get("available")}
        changed = [pid for pid in ("P1", "P2", "P3") if pid in by_id and pid in prim_dec
                   and by_id[pid].get("decision") != prim_dec[pid]]
        known = by_id and all(pid in prim_dec for pid in by_id)
        M.num(f"Silver{vk}ChangedN", num(len(changed)) if known else None)
        M.text(f"Silver{vk}ChangedWord", NUMBER_WORD.get(len(changed), str(len(changed))) if known else None)
        M.text(f"Silver{vk}ChangedList", (", ".join(changed[:-1]) + " and " + changed[-1] if len(changed) > 1 else
                                          changed[0] if changed else "none") if known else None)


def sec_secondary(M: Macros, an: FR.A) -> None:
    M.section("secondary comparisons (95%, exploratory), final variants, reference vs silver labels")
    sec = {(r.get("a"), r.get("b")): r for r in an.fa.get("secondary") or []}
    pairs = list(dict.fromkeys(list(SECONDARY) + list(sec)))

    def srow(a, b, full: bool):
        """Main text: comparison, F2 A / B, dF2 and drecall [95% CI], direction code (A / B better, n.s.). Appendix (full):
        the same with dPR-AUC."""
        r = sec.get((a, b)) or {}
        if not r.get("available"):
            return None
        c = _cmp_cells(r)
        name = f"{tex(pshort(an, a))} $-$ {tex(pshort(an, b))}"
        code = {"a_better": "A", "b_better": "B", "no_significant_difference": "n.s."}.get(r.get("direction"), "?")
        if full:
            return row([name, f"{c['fa']} / {c['fb']}", c["f2"], c["recall"], c["prauc"], code])
        return row([name, f"{c['fa']} / {c['fb']}", c["f2"], c["recall"], code])

    for a, b in pairs:
        k = f"Sec{syskey(a)}Vs{syskey(b)}"
        r = sec.get((a, b)) or {}
        ok = bool(r.get("available"))
        res = r.get("result") or {}
        M.num(k + "FtwoA", f3((res.get("a") or {}).get("f2")) if ok else None)
        M.num(k + "FtwoB", f3((res.get("b") or {}).get("f2")) if ok else None)
        for metric, mk in (("f2", "Ftwo"), ("recall", "Recall"), ("precision", "Precision")):
            x = dig(res, "delta", metric) or {}
            M.num(f"{k}Delta{mk}", s3(x.get("value")) if ok else None)
            M.num(f"{k}Delta{mk}CI", (ci(x.get("ci95"), True) or None) if ok else None)
        pa = r.get("pr_auc") or {}
        M.num(k + "DeltaPRAUC", s3(dig(pa, "delta_pr_auc", "value")) if ok and pa else None)
        M.num(k + "DeltaPRAUCCI", (ci(dig(pa, "delta_pr_auc", "ci95"), True) or None) if ok and pa else None)
        M.text(k + "Direction", direction(an, r, a, b) if ok else "not available")
    main = [x for x in (srow(a, b, False) for a, b in SECONDARY_MAIN) if x]
    allr = [x for x in (srow(a, b, True) for a, b in pairs) if x]
    M.raw("SecondaryMainRows", "\n".join(main) if main else pending_row(5))
    M.raw("SecondaryRows", "\n".join(allr) if allr else pending_row(6))
    na = [(a, b) for a, b in pairs if (a, b) in sec and not sec[(a, b)].get("available")]
    M.text("SecondaryUnavailable", "; ".join(f"{listname(an, a)} − {listname(an, b)}" for a, b in na)
           if na else "none")
    vc = an.fa.get("variant_choice") or {}
    vrows = []
    for name in dict.fromkeys(("bert_best", "lora_best", *vc)):   # the registered candidates' macros always exist
        v = vc.get(name) or {}
        K = syskey(name)
        ch = v.get("chosen")
        M.text(K + "Choice", F.VARIANT_TAG.get(ch, ch) if ch else None)
        cands = v.get("candidates") or {}
        by_tag = {F.VARIANT_TAG.get(cand, cand): c for cand, c in cands.items()}
        for tag in dict.fromkeys(("v1", "T1", "T2", *by_tag)):
            c = by_tag.get(tag)
            M.num(f"{K}Cand{mname(tag)}PRAUC", f3(c.get("pr_auc_real_dev")) if c else None)
        if v:
            vrows.append(row([tex(pname(an, name).split(" (=")[0]),
                              "; ".join(texnum(f"{tag} {f3(c.get('pr_auc_real_dev'))}") for tag, c in by_tag.items()),
                              tex(F.VARIANT_TAG.get(ch, ch) if ch else "—")]))
    M.raw("VariantRows", "\n".join(vrows) if vrows else pending_row(3))
    la = (an.fa.get("label_agreement") or {}).get(an.split) or {}
    M.num("AgreeN", num(la.get("n")))
    M.num("AgreeBinary", f3(la.get("binary_agreement")))
    M.num("AgreeKappaBinary", f3(la.get("kappa_binary")))
    M.num("AgreeSix", f3(la.get("six_way_agreement")))
    M.num("AgreeKappaSix", f3(la.get("kappa_six_way")))
    M.num("AgreeRefCritical", num(la.get("n_critical_reference")))
    M.num("AgreeSilverCritical", num(la.get("n_critical_silver")))
    conf = la.get("confusion") or {}                                 # rows: reference (panel) label, columns: silver
    cells = [(r, c, v) for r, row_ in conf.items() for c, v in (row_ or {}).items()]
    dis = [(r, c, v) for r, c, v in cells if (r == "CRITICAL") != (c == "CRITICAL")]
    by_type = collections.Counter()
    for r, c, v in dis:
        by_type[c if r == "CRITICAL" else r] += v
    top = max(by_type, key=by_type.get) if by_type else None
    M.num("AgreeBinaryDisagree", num(sum(v for *_, v in dis)) if conf else None)
    M.num("AgreeCritPlanDisagree", num(by_type.get("INPATIENT_PLAN", 0)) if conf else None)
    M.text("AgreeTopDisagreeType", FR.TYPE_NAME.get(top) if top else None)


def sec_calibration(M: Macros, inp: Inputs) -> None:
    """Threshold transfer: F2 at the real_dev threshold minus F2 at the synthetic-dev threshold, on the evaluation split, for
    every scored system of the analysis' systems table (tables/systems.csv next to the analysis JSON); systems with the same
    prediction files as one counted before (e.g. a final variant that is v1) are counted once."""
    M.section("threshold transfer: F2 at the real_dev minus the synthetic-dev threshold (<analysis>/tables/systems.csv)")
    an = view(inp.fa, comparator(inp))
    ops: dict[str, dict] = {}
    for r in inp.get("systems_table") or []:
        if r.get("split") == an.split:
            ops.setdefault(r.get("system"), {})[r.get("operating_point")] = r
    gains, seen, counted = [], set(), []
    for n, o in ops.items():
        try:
            g = float(o["real_dev_threshold"]["f2"]) - float(o["synthetic_dev_threshold"]["f2"])
        except (KeyError, TypeError, ValueError):
            continue                                     # a prompted LLM (answers only) or an incomplete row
        k = an.key(n) if n in an.systems else ("table only", n)
        if k not in seen:
            seen.add(k)
            gains.append(g)
            counted.append(n)
    M.num("CalibSystemsN", num(len(gains)) if gains else None)
    M.num("CalibGainMedian", d2(statistics.median(gains), True) if gains else None)
    M.num("CalibGainMin", s3(min(gains)) if gains else None)
    M.num("CalibGainMax", s3(max(gains)) if gains else None)
    M.num("CalibGainPositive", num(sum(g > 0 for g in gains)) if gains else None)
    seeds = sum(bool(re.search(r"_s\d+$", n)) for n in counted)
    M.num("CalibSingleSeeds", num(seeds) if gains else None)
    M.text("CalibSingleSeedsWord", NUMBER_WORD.get(seeds, str(seeds)) if gains else None)


POSTHOC_PAIRS = {("lora", "lora_twin"): "Pone", ("lora_lookalikes_with", "lora_lookalikes_without"): "Pthree",
                 ("bert_lookalikes_with", "bert_lookalikes_without"): "PthreeBert"}
POSTHOC_RUNS = {"lora_lookalikes_with": "LoraWith", "lora_lookalikes_without": "LoraWithout",
                "bert_lookalikes_with": "BertWith", "bert_lookalikes_without": "BertWithout"}
SEED_WORD = {"13": "Thirteen", "14": "Fourteen", "15": "Fifteen"}


def _count_of(x) -> int | None:
    """The count of a "13 of 19" cell (or an int)."""
    if isinstance(x, int):
        return x
    m = re.match(r"\s*(\d+)\s+of\s+(\d+)", str(x or ""))
    return int(m.group(1)) if m else None


def _total_of(x) -> int | None:
    m = re.match(r"\s*\d+\s+of\s+(\d+)", str(x or ""))
    return int(m.group(1)) if m else None


def sec_posthoc(M: Macros, inp: Inputs) -> None:
    """Post-hoc checks on the real_dev notes (exploratory; results/final/posthoc_dev_checks.json, written by
    consulttrace.eval.posthoc_dev; no real_test number): each pair of P1/P3 systems ranked to the same number of flags,
    K = the number either system flags at its own real-dev threshold (Ka for A's, Kb for B's), and the training runs behind
    the P3 arms. Every macro exists (---) when the file is missing."""
    M.section("post-hoc real_dev checks: matched numbers of flags, P3 arm runs (results/final/posthoc_dev_checks.json)")
    ph = inp.get("posthoc") or {}
    pairs = {(p.get("a"), p.get("b")): p for p in ph.get("pairs") or []}
    for (a, b), K in POSTHOC_PAIRS.items():
        p = pairs.get((a, b)) or {}
        flags = p.get("flags_at_real_dev_threshold") or {}
        pr = p.get("pr_auc") or {}
        M.num(f"Ph{K}FlagsA", num(flags.get(a)))
        M.num(f"Ph{K}FlagsB", num(flags.get(b)))
        M.num(f"Ph{K}PRAUCA", f3(pr.get(a)))
        M.num(f"Ph{K}PRAUCB", f3(pr.get(b)))
        by_k = {m.get("k"): m for m in p.get("matched") or []}
        for kk, side_flags in (("Ka", flags.get(a)), ("Kb", flags.get(b))):
            m = by_k.get(side_flags) or {}
            M.num(f"Ph{K}{kk}", num(m.get("k")))
            for side in ("a", "b"):
                r = m.get(side) or {}
                S = f"Ph{K}{kk}{side.upper()}"
                M.num(S + "Found", num(r.get("tp")))
                M.num(S + "FP", num(r.get("fp")))
                fbt = r.get("fp_by_type") or {}
                for t, tk in (("INPATIENT_PLAN", "InpatientPlan"), ("HISTORY", "History"), ("DONE_INPATIENT", "DoneInpatient"),
                              ("RULED_OUT", "RuledOut"), ("OTHER", "Other")):
                    M.num(S + "FP" + tk, num(fbt.get(t)))
                fbs = r.get("found_by_subtype") or {}
                for st, sk in SUBKEY.items():
                    M.num(S + sk, num(_count_of(fbs.get(st))))
        first = ((p.get("matched") or [{}])[0].get("a") or {}).get("found_by_subtype") or {}
        for st, sk in SUBKEY.items():
            M.num(f"Ph{K}{sk}N", num(_total_of(first.get(st))))
    runs = ph.get("p3_arm_runs") or []
    by_run = {}
    for r in runs:
        sd = re.search(r"_s(\d+)$", str(r.get("run") or ""))
        if r.get("system") in POSTHOC_RUNS and sd and sd.group(1) in SEED_WORD:
            by_run[(r["system"], sd.group(1))] = r
    for sysname, RK in POSTHOC_RUNS.items():
        for sd, SW in SEED_WORD.items():
            r = by_run.get((sysname, sd)) or {}
            K = f"Run{RK}S{SW}"
            M.num(K + "SynPRAUC", f3(r.get("synthetic_dev_pr_auc")))
            M.num(K + "DevPRAUC", f3(r.get("real_dev_pr_auc")))
            M.num(K + "ValFinal", f3(r.get("val_loss_final")))
            M.num(K + "ValMin", f3(r.get("val_loss_min")))
            M.num(K + "ValMinIter", num(r.get("val_loss_min_iter")))
            M.num(K + "TrainMax", f2(r.get("train_loss_max_after_iter_100")))
            M.num(K + "TrainMaxIter", num(r.get("train_loss_max_iter")))
    lora = [r.get("real_dev_pr_auc") for (sysname, _), r in by_run.items() if sysname.startswith("lora_")
            and r.get("real_dev_pr_auc") is not None]
    M.num("RunLoraArmsN", num(len(lora)) if lora else None)
    M.text("RunLoraArmsNWord", NUMBER_WORD.get(len(lora), str(len(lora))) if lora else None)
    M.num("RunLoraArmsDevPRAUCMin", f3(min(lora)) if lora else None)
    M.num("RunLoraArmsDevPRAUCMax", f3(max(lora)) if lora else None)
    # appendix tables
    an = view(inp.fa, comparator(inp))
    pair_name = {"Pone": "P1", "Pthree": "P3 (LoRA-Qwen)", "PthreeBert": "P3 arms, BERT"}
    arm_name = {"lora_lookalikes_with": "with look-alikes", "lora_lookalikes_without": "without look-alikes",
                "bert_lookalikes_with": "with look-alikes", "bert_lookalikes_without": "without look-alikes"}
    run_name = {"lora_lookalikes_with": "LoRA-Qwen, with", "lora_lookalikes_without": "LoRA-Qwen, without",
                "bert_lookalikes_with": "BERT, with", "bert_lookalikes_without": "BERT, without"}
    rows = []
    for (a, b), K in POSTHOC_PAIRS.items():
        p = pairs.get((a, b))
        if not p:
            continue
        for i, m in enumerate(p.get("matched") or []):
            for j, (side, n) in enumerate((("a", a), ("b", b))):
                r = m.get(side) or {}
                fbt, fbs = r.get("fp_by_type") or {}, r.get("found_by_subtype") or {}
                first = not i and not j
                rows.append(row([tex(pair_name[K]) if first else "", texnum(num(m.get("k"))) if not j else "",
                                 tex(arm_name.get(n) or (pshort(an, n) if n in an.systems else n)),
                                 texnum(num(r.get("tp"))),
                                 texnum(num(r.get("fp")))]
                                + [texnum(num(fbt.get(t))) for t in ("INPATIENT_PLAN", "HISTORY", "DONE_INPATIENT", "OTHER")]
                                + [texnum(num(_count_of(fbs.get("MED_START"))))]))
        rows.append(r"\addlinespace")
    M.raw("PosthocMatchedRows", "\n".join(rows[:-1]) if rows else pending_row(10))
    rrows = []
    for sysname, RK in POSTHOC_RUNS.items():
        for sd in SEED_WORD:
            r = by_run.get((sysname, sd))
            if not r:
                continue
            val = (f"{f3(r.get('val_loss_final'))} / {f3(r.get('val_loss_min'))} ({num(r.get('val_loss_min_iter'))})"
                   if r.get("val_loss_final") is not None else "—")
            trn = (f"{f3(r.get('train_loss_max_after_iter_100'))} ({num(r.get('train_loss_max_iter'))})"
                   if r.get("train_loss_max_after_iter_100") is not None else "—")
            rrows.append(row([tex(run_name[sysname]), sd,
                              texnum(f3(r.get("synthetic_dev_pr_auc"))), texnum(f3(r.get("real_dev_pr_auc"))),
                              texnum(val), texnum(trn)]))
    M.raw("PosthocRunRows", "\n".join(rrows) if rrows else pending_row(6))


def _ci95(d: dict | None) -> str | None:
    """A {lo, hi} bootstrap interval as '[lo, hi]' (3 decimals)."""
    return ci([d.get("lo"), d.get("hi")]) if d and d.get("lo") is not None and d.get("hi") is not None else None


def _ci95pct(d: dict | None) -> str | None:
    return (f"[{pct(d['lo'])}, {pct(d['hi'])}]" if d and d.get("lo") is not None and d.get("hi") is not None
            else None)


def sec_open_weight(M: Macros, inp: Inputs) -> None:
    """The registered optional open-weight check of the panel (results/final/panel_open_weight_check.json, written by
    consulttrace.panel.open_weight_check; real_dev only, round 0, post hoc; changes no decision): the same five judge prompts
    on an open-weight model, compared with the frozen Claude-panel labels, within each panel, and with the silver labels."""
    M.section("open-weight check of the AI panel (results/final/panel_open_weight_check.json; real_dev, round 0)")
    ow = inp.get("open_weight") or {}
    vf, vr = ow.get("vs_claude_final") or {}, ow.get("vs_claude_r0maj") or {}
    bs = vf.get("bootstrap_95") or {}
    comp = ow.get("completeness") or {}
    M.num("OwNotes", num(comp.get("notes")))
    M.num("OwStatements", num(vf.get("n")))
    M.num("OwUnanswered", num(comp.get("judge_answers_unanswered")))
    M.num("OwRuntimeMin", (f"{(ow.get('runtime') or {})['total_minutes']:.0f}"
                           if (ow.get("runtime") or {}).get("total_minutes") is not None else None))
    M.num("OwAgreeSix", pct(vf.get("accuracy_6way")))
    M.num("OwAgreeSixCI", _ci95pct(bs.get("accuracy_6way")))
    M.num("OwKappaSix", f3(vf.get("kappa_6way")))
    M.num("OwKappaSixCI", _ci95(bs.get("kappa_6way")))
    M.num("OwAgreeBin", pct(vf.get("accuracy_binary")))
    M.num("OwKappaBin", f3(vf.get("kappa_binary")))
    M.num("OwKappaBinCI", _ci95(bs.get("kappa_binary")))
    c = vf.get("critical") or {}
    M.num("OwCritClaude", num(c.get("reference_critical")))
    M.num("OwCritOw", num(c.get("panel_critical")))
    M.num("OwCritBoth", num(c.get("tp")))
    M.num("OwCritPrecision", f3(c.get("precision")))
    M.num("OwCritPrecisionCI", _ci95(bs.get("critical_precision")))
    M.num("OwCritRecall", f3(c.get("recall")))
    M.num("OwCritRecallCI", _ci95(bs.get("critical_recall")))
    conf = vf.get("confusion") or {}
    labs, mat = conf.get("labels") or [], conf.get("matrix") or []
    idx = {lab: i for i, lab in enumerate(labs)}

    def cell(r, k):
        return mat[idx[r]][idx[k]] if mat and r in idx and k in idx else None

    crit = idx.get("CRITICAL")
    dis = (sum(mat[crit][j] for j in range(len(mat)) if j != crit) + sum(mat[i][crit] for i in range(len(mat)) if i != crit)
           if mat and crit is not None else None)
    cp = (cell("CRITICAL", "INPATIENT_PLAN") or 0) + (cell("INPATIENT_PLAN", "CRITICAL") or 0) if mat else None
    M.num("OwBinDisagree", num(dis))
    M.num("OwBinDisagreeCritPlan", num(cp))
    M.num("OwOtherToHistory", num(cell("OTHER", "HISTORY")))
    r0 = ow.get("round0_agreement") or {}
    for who, K in (("open_weight", "Ow"), ("claude_same_statements", "Claude")):
        a = r0.get(who) or {}
        M.num(f"{K}FleissSix", f3(a.get("fleiss_kappa_6way")))
        M.num(f"{K}FleissBin", f3(a.get("fleiss_kappa_binary")))
        M.num(f"{K}UnanimousSix", pct(dig(a, "unanimous_6way", "rate")))
    sv = ow.get("silver") or {}
    sb = sv.get("bootstrap_95") or {}
    for who, K in (("open_weight_panel", "Ow"), ("claude_final", "Claude")):
        M.num(f"{K}SilverKappaBin", f3((sv.get(who) or {}).get("kappa_binary")))
        M.num(f"{K}SilverKappaBinCI", _ci95((sb.get(who) or {}).get("kappa_binary")))
    # appendix table: one row per comparison (reference first)
    def trow(name, ref, d, boot):
        cc = d.get("critical") or {}
        kb = texnum(f3(d.get("kappa_binary"))) + (r"\newline " + texnum(_ci95(boot)) if _ci95(boot) else "")
        return row([tex(name), tex(ref), texnum(pct(d.get("accuracy_6way"))), texnum(f3(d.get("kappa_6way"))),
                    texnum(pct(d.get("accuracy_binary"))), kb,
                    r"\,/\,".join(texnum(num(cc.get(k))) for k in ("reference_critical", "panel_critical", "tp")),
                    texnum(f3(cc.get("precision"))), texnum(f3(cc.get("recall")))])

    rows = []
    if vf:
        rows.append(trow("Mistral, round 0", "Claude, final", vf, bs.get("kappa_binary")))
    if vr:
        rows.append(trow("Mistral, round 0", "Claude, round 0", vr, None))
    for who, name in (("open_weight_panel", "Mistral, round 0"), ("claude_final", "Claude, final")):
        if sv.get(who):
            rows.append(trow(name, "silver", sv[who], (sb.get(who) or {}).get("kappa_binary")))
    M.raw("OpenWeightRows", "\n".join(rows) if rows else pending_row(9))
    wrows = []
    for who, name in (("open_weight", "Mistral judges"), ("claude_same_statements", "Claude judges")):
        a = r0.get(who)
        if a:
            wrows.append(row([tex(name), texnum(f3(a.get("fleiss_kappa_6way"))), texnum(f3(a.get("fleiss_kappa_binary"))),
                              texnum(pct(dig(a, "unanimous_6way", "rate"))),
                              texnum(pct(dig(a, "unanimous_binary", "rate")))]))
    M.raw("OpenWeightWithinRows", "\n".join(wrows) if wrows else pending_row(5))


def sec_dev(M: Macros, inp: Inputs) -> None:
    """Dev-only evidence for the discussion: the dry run (same numbers as the main macros in draft mode), the section
    evidence and the paraphrased real_dev failure cases of the concrete-example file (no statement id, no note text)."""
    M.section("dev evidence (the dev dry run; results/final/examples/dev_cases.json)")
    an = view(inp.dry, comparator(inp))
    for n in DEV_SYSTEMS:
        k = "Dev" + syskey(n)
        m = an.op(n) if an.available(n) else None
        syn = an.op(n, "synthetic") if an.available(n) else None
        M.num(k + "Ftwo", f3((m or {}).get("f2")))
        M.num(k + "FtwoSyn", f3((syn or {}).get("f2")))
        M.num(k + "PRAUC", f3(an.pr_auc(n)) if m else None)
        M.num(k + "FP", num((m or {}).get("fp")))
        M.num(k + "FPInpatientPlan", num(dig(m or {}, "fp_by_type", "INPATIENT_PLAN", "fp")))
        M.num(k + "FPNote", f2((m or {}).get("fp_per_note")))
    best, ours = an.best(), an.ours()
    M.text("DevBestShort", pshort(an, best) if best else None)
    M.num("DevBestFtwo", f3((an.op(best) or {}).get("f2")) if best else None)
    M.text("DevOursShort", pshort(an, ours) if ours else None)
    M.num("DevOursFtwo", f3((an.op(ours) or {}).get("f2")) if ours else None)
    dc = inp.get("dev_cases") or {}
    se = dc.get("section_evidence") or {}
    tr = se.get("train") or {}
    for k, part in (("Crit", "critical"), ("Look", "lookalikes")):
        x = tr.get(part) or {}
        M.num(f"SectionEvTrain{k}", num(x.get("n")))
        M.num(f"SectionEvTrain{k}InPlan", num(x.get("in_plan")))
        M.num(f"SectionEvTrain{k}InPlanPct", pct(x["in_plan"] / x["n"]) if x.get("n") else None)
    for role, k in (("bert_best", "BertFinal"), ("lora_best", "LoraFinal")):
        x = dig(se, "real_dev", role) or {}
        M.num(f"SectionEv{k}FP", num(x.get("fp")))
        M.num(f"SectionEv{k}FPInPlan", num(x.get("fp_in_plan")))
        M.num(f"SectionEv{k}FN", num(x.get("fn")))
        M.num(f"SectionEv{k}CritOutside", num(x.get("critical_outside_plan")))
        M.num(f"SectionEv{k}CritOutsideMissed", num(x.get("critical_outside_plan_missed")))
    rows = []
    for c in dc.get("cases") or []:
        if c.get("phase") != "real_dev" or "text" in c:
            continue  # never a real_test case, never note text (D35/D36)
        cells = [tex(c.get("paraphrase", "")), r"\textsc{" + tex(c.get("section", "").lower()) + "}",
                 tex(type_label(c.get("panel_label"), c.get("panel_subtype")))]
        for role in ("bert_best", "lora_best"):
            d = (c.get("decisions") or {}).get(role) or {}
            cells.append(texnum(f"{FR.score(d.get('score'))} (\\#{d.get('rank', '?')})") + (" flagged" if d.get("flagged")
                                                                                              else " not flagged"))
        cells.append(tex(c.get("cause", "")))
        rows.append(row(cells))
    M.raw("DevCaseRows", "\n".join(rows) if rows else pending_row(6))
    thr = {r: dig(dc, "systems", r, "threshold_real_dev") for r in ("bert_best", "lora_best")}
    M.num("DevCaseBertThreshold", FR.score(thr["bert_best"]) if thr["bert_best"] is not None else None)
    M.num("DevCaseLoraThreshold", FR.score(thr["lora_best"]) if thr["lora_best"] is not None else None)


def sec_syn_example(M: Macros, inp: Inputs) -> None:
    M.section("one synthetic dev note through the final systems (results/final/examples/syn_example.json; public text)")
    ex = inp.get("syn_example") or {}
    rows = []
    order = {"c4": 0, "d1": 1, "c1": 2, "c3": 3, "c2": 4, "d4": 5, "d5": 6, "d3": 7, "d2": 8}
    seen = set()
    for s in sorted(ex.get("statements") or [], key=lambda s: (order.get(s.get("item_id"), 99), not s.get("main"),
                                                                s.get("section") != "ASSESSMENT AND PLAN",
                                                                s.get("statement_id"))):
        if s.get("item_id") in seen:
            continue  # an item planted twice (plan and medication list) is shown once
        seen.add(s.get("item_id"))
        cells = [tex(s.get("item_id", "")), tex(type_label(s.get("label"), s.get("subtype"))), tex(s.get("text", ""))]
        for role in ("bert_best", "lora_best"):
            d = (s.get("decisions") or {}).get(role) or {}
            mark = r"\checkmark" if d.get("correct") else r"$\times$"
            cells.append(texnum(FR.score(d.get("score"))) + (" flagged " if d.get("flagged") else " ") + mark)
        rows.append(row(cells))
    M.raw("SynExampleRows", "\n".join(rows) if rows else pending_row(5))
    sy = ex.get("systems") or {}
    M.num("SynExampleBertThreshold", FR.score(dig(sy, "bert_best", "threshold_real_dev")))
    M.num("SynExampleLoraThreshold", FR.score(dig(sy, "lora_best", "threshold_real_dev")))
    M.num("SynExampleStatements", num(dig(ex, "note", "n_statements")))
    ns = ex.get("note_summary") or {}
    for role, k in (("bert_best", "Bert"), ("lora_best", "Lora")):
        M.num(f"SynExample{k}FP", num(dig(ns, role, "fp")))
        M.num(f"SynExample{k}TP", num(dig(ns, role, "tp")))
        M.num(f"SynExample{k}Critical", num(dig(ns, role, "n_critical")))


def sec_latency(M: Macros, inp: Inputs) -> None:
    M.section("latency and cost (results/final/latency.json)")
    R = inp.get("latency") or {}
    gib = 1024 ** 3
    key = {"bioclinicalbert": "BertOne", "bioclinicalbert_ens": "Bert", "qwen2.5-1.5b_lora": "LoraOne",
           "qwen2.5-1.5b_lora_ens": "Lora", "qwen2.5-1.5b_yesno_zero": "Twin", "llm_llama70b_zero": "Llama",
           "llm_gptoss120b_zero": "Gptoss", "llm_llama70b_realdevshot": "LlamaShot"}
    by = {s.get("system"): s for s in R.get("systems") or [] if not s.get("error")}
    rows, secs = [], {}
    for sysname, k in key.items():
        s = by.get(sysname) or {}
        t = s.get("timed") or {}
        pk = dig(s, "memory", "peak_bytes")
        dk = dig(s, "disk", "weights_bytes")
        secs[k] = t.get("seconds_per_note")
        M.num(f"Latency{k}Note", f"{t['seconds_per_note']:.3f}" if t.get("seconds_per_note") is not None else None)
        M.num(f"Latency{k}StatementsPerSecond", f"{t['statements_per_second']:.1f}" if t.get("statements_per_second") else None)
        M.num(f"Latency{k}PeakGiB", f"{pk / gib:.2f}" if pk else None)
        M.num(f"Latency{k}DiskGiB", f"{dk / gib:.2f}" if dk else None)
    for s in R.get("systems") or []:
        name = LATENCY_NAME.get(s.get("system")) or F.LATENCY_NAMES.get(s.get("system"), s.get("system"))
        if s.get("error"):
            rows.append(row([tex(name), rf"\multicolumn{{5}}{{l}}{{failed}}"]))
            continue
        t = s.get("timed") or {}
        pk = dig(s, "memory", "peak_bytes")
        dk = dig(s, "disk", "weights_bytes")
        rows.append(row([tex(name), tex(f"{s.get('device', '?')}, {s.get('precision', '?')}"),
                         f"{t.get('seconds_per_note', 0):.3f}", f"{t.get('statements_per_second', 0):.1f}",
                         f"{pk / gib:.2f}" if pk else DASH, f"{(dk / gib) if dk else 0:.2f}"]))
    M.raw("LatencyRows", "\n".join(rows) if rows else pending_row(6))
    a, b = secs.get("Llama"), secs.get("Bert")
    M.num("LatencyRatioLlamaBert", f"{a / b:.1f}" if a and b else None)
    mem = {k: dig(by.get(s) or {}, "memory", "peak_bytes") for s, k in key.items()}
    M.num("LatencyMemRatioLlamaBert", str(int(mem["Llama"] / mem["Bert"])) if mem.get("Llama") and mem.get("Bert") else None)
    for slow, fast in (("Llama", "Bert"), ("Llama", "Lora"), ("Llama", "Gptoss")):
        a, b = secs.get(slow), secs.get(fast)       # whole times faster, rounded down: "more than N times faster"
        M.num(f"LatencySpeedup{slow}{fast}", str(int(a / b)) if a and b else None)
    n = R.get("notes") or {}
    M.text("LatencyHardware", dig(R, "hardware", "string"))
    M.num("LatencyNotes", num(n.get("n_notes")))
    M.num("LatencyStatements", num(n.get("n_statements")))
    M.num("LatencyWarmup", num(n.get("warmup")))
    M.text("LatencyCost", R.get("cost"))


def sec_stage2(M: Macros, inp: Inputs) -> None:
    M.section("Stage 2, exploratory (results/stage2/stage2_results.json; test-split notes)")
    S = inp.get("stage2") or {}
    ds = S.get("dataset") or {}
    kept = ds.get("kept") or {}
    M.num("StageTwoLetters", num(ds.get("letters_written")))
    M.num("StageTwoNotes", num(ds.get("notes_written")))
    M.num("StageTwoKeptLetters", num(kept.get("letters")))
    M.num("StageTwoKeptNotes", num(kept.get("notes")))
    M.num("StageTwoKeptComplete", num(kept.get("letters_complete")))
    M.num("StageTwoKeptOmission", num(kept.get("letters_omission")))
    M.num("StageTwoPairs", num(kept.get("pairs")))
    M.num("StageTwoOmitted", num(kept.get("omitted_pairs")))
    a = (S.get("detector_a") or {}).get("metrics") or {}
    b = (S.get("detector_b") or {}).get("metrics") or {}
    dets = (("Lex", "Lexical (token-set ratio)", a.get("lexical") or {}),
            ("Emb", "Embedding (mpnet cosine)", a.get("embedding") or {}),
            ("Judge", "LLM judge (Mistral-Small-3.2-24B)", b))
    lists = (("Gold", "gold (oracle)", "oracle"), ("Bert", "Stage 1: BERT", "e2e:bioclinicalbert"),
             ("Lora", "Stage 1: LoRA-Qwen", "e2e:qwen2.5-1.5b_lora"))
    rows = []
    test0 = dig(a, "lexical", "oracle", "test") or {}
    M.num("StageTwoTestLetters", num(test0.get("n_letters")))
    M.num("StageTwoTestOmitted", num(test0.get("n_omitted")))
    for dk, dname, dm in dets:
        for i, (lk, lname, lkey) in enumerate(lists):
            t = dig(dm, lkey, "test") or {}
            c = t.get("ci95") or {}
            K = f"StageTwo{dk}{lk}"
            M.num(K + "Recall", d2(t.get("recall")) if t else None)
            M.num(K + "RecallCI", ci2(c.get("recall")) or None)
            M.num(K + "Precision", d2(t.get("precision")) if t else None)
            M.num(K + "FtwoS", d2(t.get("f2")) if t else None)
            M.num(K + "FA", d2(t.get("fa_per_letter")) if t else None)
            M.num(K + "FACI", ci2(c.get("fa_per_letter")) or None)
            M.num(K + "Coverage", d2(t.get("stage1_coverage")) if t and lk != "Gold" else None)
            if t:
                rows.append(row([tex(dname) if i == 0 else "", tex(lname),
                                 texnum(f"{d2(t.get('recall'))} {ci2(c.get('recall'))}"), texnum(d2(t.get("precision"))),
                                 texnum(d2(t.get("f2"))), texnum(f"{d2(t.get('fa_per_letter'))} {ci2(c.get('fa_per_letter'))}")]))
    M.raw("StageTwoRows", "\n".join(rows) if rows else pending_row(6))
    paired = (S.get("detector_a") or {}).get("paired") or []

    def pd(a_, b_, stat):
        return next((p for p in paired if p.get("a") == a_ and p.get("b") == b_ and p.get("subset") == "test"
                     and p.get("stat") == stat), {})

    for k, (a_, b_, stat) in {"LexMinusEmbRecall": ("lexical, oracle", "embedding, oracle", "recall"),
                              "BertCostRecall": ("lexical, end-to-end bioclinicalbert", "lexical, oracle", "recall"),
                              "BertCostFA": ("lexical, end-to-end bioclinicalbert", "lexical, oracle", "fa_per_letter"),
                              "LoraCostRecall": ("lexical, end-to-end qwen2.5-1.5b_lora", "lexical, oracle", "recall"),
                              "LoraCostFA": ("lexical, end-to-end qwen2.5-1.5b_lora", "lexical, oracle",
                                             "fa_per_letter")}.items():
        p = pd(a_, b_, stat)
        M.num(f"StageTwo{k}", d2(p.get("delta"), True) if p else None)
        M.num(f"StageTwo{k}CI", ci2(p.get("ci95"), True) or None if p else None)


# ------------------------------------------------------------------------------------------------------------- render
def sec_midterm(M: Macros, inp: Inputs) -> None:
    M.section("earlier analysis (midterm) on the same 60 real_test notes (silver labels, single seeds; first use): "
              "results/metrics/; the final systems on the same silver labels: final_analysis.json sensitivity")
    cmp_ = (inp.get("midterm_cmp") or {}).get("bioclinicalbert@realdev:bioclinicalbert_no_distractors@realdev") or {}
    d = cmp_.get("delta_f2") or {}
    M.num("MidtermAblationDeltaFtwo", s3(d.get("value")))
    M.num("MidtermAblationDeltaFtwoCI", ci(d.get("ci95"), True) or None)
    M.num("MidtermAblationNCritical", num(cmp_.get("n_critical")))
    rule_cmp = (inp.get("midterm_cmp") or {}).get("bioclinicalbert@realdev:rules_section") or {}
    d = rule_cmp.get("delta_f2") or {}
    M.num("MidtermBertMinusRule", s3(d.get("value")))
    M.num("MidtermBertMinusRuleCI", ci(d.get("ci95"), True) or None)
    rule = next((r for r in inp.get("midterm_summary") or [] if r.get("model") == "rules_section"
                 and r.get("split") == "real_test"), None)
    val = (lambda k: float(rule[k]) if rule and rule.get(k) not in (None, "") else None)
    M.num("MidtermRuleFtwo", f3(val("f2")))
    M.num("MidtermRuleRecall", f3(val("recall")))
    M.num("MidtermRulePrecision", f3(val("precision")))
    M.num("MidtermRuleFPNote", f2(val("fp_per_note")))
    tfidf = next((r for r in inp.get("midterm_summary") or [] if r.get("model") == "tfidf_lr@realdev"
                  and r.get("split") == "real_test"), None)
    M.num("MidtermTfidfFtwo", f3(float(tfidf["f2"])) if tfidf and tfidf.get("f2") not in (None, "") else None)
    # the same silver labels: the registered sensitivity analysis scored the final systems on them (thresholds fixed);
    # final mode only (the dry run's sensitivity analysis is on real_dev, the rule's numbers are on real_test)
    an = view(inp.fa, comparator(inp))
    fixed = dig(inp.fa or {}, "sensitivity", "label_sets", "silver", "thresholds_fixed") if inp.final else None
    silver, n_crit = {}, None
    for p in fixed or []:
        r = p.get("result") or {}
        if p.get("available") is False or not r:
            continue
        n_crit = n_crit or r.get("n_critical")
        for side in ("a", "b"):
            if p.get(side) and (r.get(side) or {}).get("f2") is not None:
                silver.setdefault(p[side], r[side]["f2"])
    floor = val("f2") if an.split == "real_test" else None
    for n in ("lora", "lora_twin", "bert", "llama"):
        M.num(f"Silver{syskey(n)}Ftwo", f3(silver.get(n)))
    M.num("SilverNCritical", num(n_crit))
    # how far the systems that reach the rule are above it: differences of the displayed (3-decimal) values, rounded half
    # up to 2 decimals (no interval: the rule is not part of the registered analysis)
    above = [Decimal(f3(v)) - Decimal(f3(floor)) for n, v in silver.items()
             if n in ("lora", "lora_twin", "bert", "llama") and floor is not None and Decimal(f3(v)) > Decimal(f3(floor))]
    q = Decimal("0.01")
    M.num("FloorMarginMin", str(min(above).quantize(q, ROUND_HALF_UP)) if above else None)
    M.num("FloorMarginMax", str(max(above).quantize(q, ROUND_HALF_UP)) if above else None)


def sec_registration(M: Macros, inp: Inputs) -> None:
    M.section("registration timeline (logs/preregistration.log; logs/test_label_reads.jsonl: authorised real_test reads)")
    stamp = re.compile(r"^(\d{4}-\d{2}-\d{2} \d{2}:\d{2}:\d{2}) IST (.*)$")
    entries = [m.groups() for m in map(stamp.match, (inp.get("prereg_log") or "").splitlines()) if m]
    rows, times = [], {}
    for pattern, what in TIMELINE:
        when = next((t for t, text in entries if text.startswith(pattern)), None)
        if when:
            rows.append(row([when, tex(what)]))
            times[pattern] = when
    reads = inp.get("test_reads") or []
    for r in reads:
        when = str(r.get("time_ist") or "")[:19].replace("T", " ")
        rows.append(row([tex(when), tex("the single authorised read of the real_test panel labels "
                                        "(logs/test_label_reads.jsonl): the registered final analysis and its "
                                        "sensitivity analyses" if len(reads) == 1 else
                                        f"authorised read of the real_test labels: {r.get('purpose', '?')}")]))
    M.raw("TimelineRows", "\n".join(rows) if rows else pending_row(2))
    for pattern, key in TIMELINE_KEY.items():
        M.text(f"RegTime{key}", times.get(pattern))
        M.text(f"RegDate{key}", (times.get(pattern) or "")[:10] or None)
    M.text("RegTimeTestRead", str(reads[0].get("time_ist") or "")[:19].replace("T", " ") if reads else None)
    M.num("TestLabelReads", num(len(reads)) if inp.get("test_reads") is not None else None)


SECTIONS = (sec_mode, sec_datasets, sec_generation, sec_eda, sec_panel, sec_showcase, sec_v2, sec_pool, sec_trainsets,
            sec_invariance, sec_results, sec_calibration, sec_posthoc, sec_open_weight, sec_dev, sec_syn_example,
            sec_latency, sec_stage2, sec_midterm, sec_registration)


def build(inp: Inputs) -> str:
    """The text of numbers.tex for these inputs (deterministic: no clock, no absolute path)."""
    M = Macros()
    for fn in SECTIONS:
        fn(M, inp)
    fa = inp.fa or {}
    head = ["% paper/numbers.tex -- GENERATED by `python -m consulttrace.report.paper_numbers`; do not edit by hand.",
            "% Regenerate: PYTHONPATH=src .venv/bin/python -m consulttrace.report.paper_numbers  (check: --check)",
            f"% Results: {inp.analysis_rel} (mode {fa.get('mode', 'missing')}, created {fa.get('created', '?')})",
            "% Inputs (SHA-256, first 16 hex digits; 'missing' = not found):"]
    for p in sorted(inp.hashes):
        head.append(f"%   {(inp.hashes[p] or 'missing')[:16]:<16}  {p}")
    flags = ["", r"\newif\ifdraftnumbers", r"\draftnumberstrue" if inp.draft else r"\draftnumbersfalse",
             r"\newif\ifpaneltest", r"\paneltesttrue" if (inp.final and inp.panel_test) else r"\paneltestfalse"]
    return "\n".join(head + flags + M.render_defs()) + "\n"


def check_text(existing: str | None, generated: str) -> list[str]:
    """[] when up to date, else a short diff (or a 'missing' line)."""
    if existing is None:
        return ["missing"]
    if existing == generated:
        return []
    return list(difflib.unified_diff(existing.splitlines(), generated.splitlines(), "numbers.tex", "generated",
                                     lineterm="", n=0))[:20] or ["differs"]


PAPER = "paper/ConsultTrace_paper.tex"
ARXIV_ABSTRACT_LIMIT = 1920        # characters, spaces included: the maximum of arXiv's abstract field
PLAIN = ((r"\noindent", ""), (r"\textminus{}", "−"), (r"\%", "%"), (r"\_", "_"), (r"\&", "&"), ("---", "—"), ("--", "–"),
         ("~", " "), (r"\,", " "), ("``", '"'), ("''", '"'), ("{}", ""))


def abstract_text(paper: str, numbers_tex: str) -> str:
    """The paper's abstract as plain text, as it goes into arXiv's abstract field: the generated macros expanded, the few
    LaTeX constructs it uses spelled out, comments and other commands dropped, white space collapsed."""
    m = re.search(r"\\begin\{abstract\}(.*?)\\end\{abstract\}", paper, re.S)
    if not m:
        return ""
    s = "\n".join(re.sub(r"(?<!\\)%.*", "", line) for line in m.group(1).splitlines())
    defs = {d.group(1): d.group(2) for d in re.finditer(r"^\\newcommand\{\\([A-Za-z]+)\}\{(.*)\}$", numbers_tex, re.M)}
    for _ in range(3):                                   # macros whose bodies use other macros
        s = re.sub(r"\\([A-Za-z]+)(?:\{\})?", lambda k: defs.get(k.group(1), k.group(0)), s)
    for a, b in PLAIN:
        s = s.replace(a, b)
    s = re.sub(r"\\[A-Za-z]+\*?", "", s).replace("{", "").replace("}", "")
    return re.sub(r"\s+", " ", s).strip()


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0], formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--root", default=str(ROOT), help="repository root the inputs are read from (default: this repository)")
    ap.add_argument("--source", default=None, help=f"final-analysis JSON (default: {ANALYSIS_FINAL} if it exists, else "
                                                   f"{ANALYSIS_DRY})")
    ap.add_argument("--out", default=OUT, help=f"output file (default: {OUT}, relative to --root)")
    ap.add_argument("--check", action="store_true", help="do not write; exit 1 if the output is missing or stale")
    ap.add_argument("--print", dest="print_only", action="store_true", help="print the generated file and exit")
    ap.add_argument("--abstract-length", action="store_true",
                    help=f"print the length of the paper's abstract with the generated numbers (plain text, as arXiv's "
                         f"abstract field takes it) and exit; exit 1 above {ARXIV_ABSTRACT_LIMIT:,} characters")
    a = ap.parse_args(argv)
    root = Path(a.root)
    if a.source and not _exists(Path(a.source) if Path(a.source).is_absolute() else root / a.source):
        print(f"--source {a.source}: file not found", file=sys.stderr)
        return 2
    inp = load(root, a.source)
    if a.source and inp.fa is None:
        print(f"--source {a.source}: not a readable final-analysis JSON", file=sys.stderr)
        return 2
    text = build(inp)
    if a.print_only:
        sys.stdout.write(text)
        return 0
    if a.abstract_length:
        abstract = abstract_text(read_text(root / PAPER) or "", text)
        print(f"abstract: {len(abstract):,} characters including spaces (arXiv limit {ARXIV_ABSTRACT_LIMIT:,}), "
              f"{len(abstract.split())} words")
        return 0 if 0 < len(abstract) <= ARXIV_ABSTRACT_LIMIT else 1
    out = Path(a.out) if Path(a.out).is_absolute() else root / a.out
    what = (f"{inp.analysis_rel} (mode {(inp.fa or {}).get('mode', 'missing')}; "
            f"{'DRAFT numbers' if inp.draft else 'final numbers'})")
    if a.check:
        problems = check_text(read_text(out), text)
        if not problems:
            print(f"{a.out} is up to date ({what}).")
            return 0
        print(f"STALE {a.out} (regenerate: python -m consulttrace.report.paper_numbers):", *problems, sep="\n  ")
        return 1
    if read_text(out) != text:
        write_text(out, text)
        print(f"{a.out} written from {what}.")
    else:
        print(f"{a.out} unchanged ({what}).")
    return 0


if __name__ == "__main__":
    sys.exit(main())
