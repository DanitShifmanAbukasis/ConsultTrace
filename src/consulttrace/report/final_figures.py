"""Figures of the final presentation (and of the README), read from the result files; no number is typed by hand.

Every figure function takes the loaded inputs (`Inputs`) and an output folder and returns the PNG it wrote, or None when
its inputs do not exist yet; a stale PNG of the same name is then deleted, so neither the deck nor the README can show an
outdated figure (the deck shows an amber PENDING box instead). Figures are drawn at the size they take on the slide
(inches), so their text stays readable there (>= 11 pt).

Inputs (paths relative to --root, default: the repository root; `REL` below):
  results/final/final_analysis.json            registered final analysis (consulttrace.eval.final_analysis, schema 1);
                                               Inputs(analysis=...) reads another file instead, e.g. the dev dry run
  results/final/dev_dry_run/final_analysis.json  the dev dry run: only the dev evidence that motivated D is read from it
  results/final/latency.json                   latency and cost (consulttrace.eval.latency)
  data/synthetic/panel_validation/final/stats.json, data/real/panel/{dev,test}/final/stats.json   AI panel (panel.stats)
  data/synthetic/v2/acceptance.json            data-v2 acceptance check with the registered decision and the pilot history
                                               (gen.v2_acceptance; each pilot's acceptance_pilot.json + plan_summary.json)
  data/real/distill/pool_manifest.json, teacher_summary.json   distillation (D) pool and teacher (consulttrace.distill)
  results/qa/v2_exemplar_pool_vs_real_test.json  near-duplicate check of the v2 style exemplars against the test notes
  results/stage2/stage2_results.json           Stage 2, exploratory (stage2.run)
  results/final/variant_choice.json, ablation_model_choice.json   the registered dev-only choices (final variants, primary-3
                                               model), read until the final analysis carries them
  results/final/examples/{syn_example,dev_cases}.json   concrete examples (consulttrace.report.final_examples)
  + the midterm files the deck also reads (results/metrics/, results/experiment_logs/, reports/eda/eda_stats.json, ...)

Usage:
  PYTHONPATH=src .venv/bin/python -m consulttrace.report.final_figures                 # -> visuals/result_figures/
  PYTHONPATH=src .venv/bin/python -m consulttrace.report.final_figures --root build/mock_final --out build/mock_final/figures
  PYTHONPATH=src .venv/bin/python -m consulttrace.report.final_figures --write-mock build/mock_final   # fake inputs (layout tests)
"""
from __future__ import annotations

import argparse
import json
import math
import re
import textwrap
from dataclasses import dataclass
from pathlib import Path

import matplotlib
import matplotlib.ticker

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib import font_manager  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402
from matplotlib.patches import Patch  # noqa: E402

ROOT = Path(__file__).resolve().parents[3]
OUT = ROOT / "visuals" / "result_figures"
MOCK_MARKER = "MOCK_DATA.json"  # a root holding this file is fake data: every slide and figure is watermarked

REL = {
    "final": "results/final/final_analysis.json",
    "dry": "results/final/dev_dry_run/final_analysis.json",   # dev evidence only (what motivated D); never a test number
    "latency": "results/final/latency.json",
    "showcase": "results/final/showcase/panel_deliberation_showcase.json",
    "panel_syn": "data/synthetic/panel_validation/final/stats.json",
    "panel_dev": "data/real/panel/dev/final/stats.json",
    "panel_test": "data/real/panel/test/final/stats.json",
    "v2": "data/synthetic/v2/acceptance.json",
    "pool": "data/real/distill/pool_manifest.json",
    "teacher": "data/real/distill/teacher_summary.json",
    "qa_exemplars": "results/qa/v2_exemplar_pool_vs_real_test.json",
    "stage2": "results/stage2/stage2_results.json",
    "eda": "reports/eda/eda_stats.json",
    "dataset": "data/processed/dataset_summary.json",
    "mtsamples": "data/real/mtsamples_stats.json",
    "errors": "results/error_analysis/error_taxonomy.json",
    "silver_agreement": "data/real/annotation/agreement.json",
    # the registered dev-only choices, recorded before the final run (final_analysis --choose-variants /
    # --choose-ablation-model); used until the final analysis carries them itself
    "variant_record": "results/final/variant_choice.json",
    "p3_record": "results/final/ablation_model_choice.json",
    # concrete examples (consulttrace.report.final_examples): one synthetic note and real_dev failure cases, text-free
    "ex_syn": "results/final/examples/syn_example.json",
    "ex_dev": "results/final/examples/dev_cases.json",
}
METRICS_DIR, EXPLOG_DIR = "results/metrics", "results/experiment_logs"
READ_LEDGER = "logs/test_label_reads.jsonl"
PREREG_LOG, REGISTRATION_DIR = "logs/preregistration.log", "logs/registration"

TYPES = ("CRITICAL", "HISTORY", "RULED_OUT", "DONE_INPATIENT", "INPATIENT_PLAN", "OTHER")
LOOKALIKES = ("INPATIENT_PLAN", "DONE_INPATIENT", "HISTORY", "RULED_OUT", "OTHER")
SUBTYPES = ("MED_START", "MED_CHANGE", "FOLLOW_UP_TEST", "FOLLOW_UP_VISIT", "MONITORING", "RESTRICTION")
SUBTYPE_NAMES = {"MED_START": "new drug", "MED_CHANGE": "drug change", "FOLLOW_UP_TEST": "follow-up test",
                 "FOLLOW_UP_VISIT": "follow-up visit", "MONITORING": "monitoring", "RESTRICTION": "restriction"}
TYPE_NAMES = {"CRITICAL": "Critical", "HISTORY": "History", "RULED_OUT": "Ruled out", "DONE_INPATIENT": "Done in hospital",
              "INPATIENT_PLAN": "In-hospital plan", "OTHER": "Other"}
JUDGES = ("hospitalist", "pcp", "consultant", "pharmacist", "toc_nurse")  # = consulttrace.panel.common.JUDGES
ROLE_TITLES = {"hospitalist": "Hospitalist", "pcp": "Primary-care physician", "consultant": "Consulting specialist",
               "pharmacist": "Clinical pharmacist", "toc_nurse": "Transitions-of-care nurse"}
ROLE_SHORT = {"hospitalist": "Hospitalist", "pcp": "PCP", "consultant": "Specialist", "pharmacist": "Pharmacist",
              "toc_nurse": "TOC nurse"}

# ---------------------------------------------------------------------------------------------------------- systems
# (long name for figures and tables, short name for titles); unknown systems fall back to their JSON label
DISPLAY = {
    "lora": ("Qwen2.5-1.5B + LoRA", "LoRA-Qwen"),
    "lora_twin": ("untrained Qwen2.5-1.5B", "untrained Qwen"),
    "bert": ("Bio_ClinicalBERT", "BERT"),
    "llama": ("Llama-3.3-70B zero-shot", "Llama-70B"),
    "gptoss": ("gpt-oss-120b zero-shot", "gpt-oss-120b"),
    "llama_realdev_shot": ("Llama-70B, 2 real examples", "Llama-70B, 2 real examples"),
    "lora_best": ("LoRA-Qwen, final variant", "final LoRA"),
    "bert_best": ("BERT, final variant", "final BERT"),
    "lora_T1": ("LoRA, two epochs", "LoRA, two epochs"),
    "lora_T2": ("LoRA, 3× in-hospital look-alikes", "LoRA, 3× in-hospital look-alikes"),
    "lora_v2": ("LoRA on data v2", "LoRA v2"),
    "bert_T1": ("BERT, label smoothing", "BERT, label smoothing"),
    "bert_T2": ("BERT, weighted in-hospital look-alikes", "BERT, weighted in-hospital look-alikes"),
    "bert_v2": ("BERT on data v2", "BERT v2"),
    "lora_S": ("LoRA + real dev notes", "LoRA + real dev notes"),
    "bert_S": ("BERT + real dev notes", "BERT + real dev notes"),
    "bert_D": ("BERT + Llama-labelled consults", "BERT + Llama-labelled consults"),
    "lora_D": ("LoRA + Llama-labelled consults", "LoRA + Llama-labelled consults"),
    "lora_lookalikes_with": ("LoRA, with look-alikes (matched)", "LoRA with"),
    "lora_lookalikes_without": ("LoRA, without look-alikes", "LoRA without"),
    "bert_lookalikes_with": ("BERT, with look-alikes (matched)", "BERT with"),
    "bert_lookalikes_without": ("BERT, without look-alikes", "BERT without"),
    "lora_R0": ("LoRA R0 (full v1 training set)", "LoRA R0"),
    "lora_R1": ("LoRA R1 (no A1-relabelled positives)", "LoRA R1"),
    "lora_R2": ("LoRA R2 (no random positives)", "LoRA R2"),
    "bert_R0": ("BERT R0 (full v1 training set)", "BERT R0"),
    "bert_R1": ("BERT R1 (no A1-relabelled positives)", "BERT R1"),
    "bert_R2": ("BERT R2 (no random positives)", "BERT R2"),
}
ORDER = list(DISPLAY)
MAIN_SET = ("gptoss", "llama", "llama_realdev_shot", "lora_twin", "lora", "bert", "lora_best", "bert_best", "lora_S", "bert_S",
            "bert_D", "lora_D")
# the chosen candidate of a final variant in plain words (no internal codes such as T1, S, D in names or figure labels)
VARIANT_TAG = {"lora": "v1", "bert": "v1", "lora_T1": "two epochs", "lora_T2": "3× in-hospital look-alikes",
               "lora_v2": "data v2", "bert_T1": "label smoothing", "bert_T2": "weighted in-hospital look-alikes",
               "bert_v2": "data v2"}
# latency.json system -> final-analysis system (the registered final systems)
LATENCY_TO_SYSTEM = {"bioclinicalbert_ens": "bert", "qwen2.5-1.5b_lora_ens": "lora", "qwen2.5-1.5b_yesno_zero": "lora_twin",
                     "llm_llama70b_zero": "llama", "llm_gptoss120b_zero": "gptoss",
                     "llm_llama70b_realdevshot": "llama_realdev_shot"}
LATENCY_NAMES = {"bioclinicalbert": "BERT (1 seed)", "bioclinicalbert_ens": "BERT (3 seeds)",
                 "qwen2.5-1.5b_lora": "LoRA-Qwen (1 seed)", "qwen2.5-1.5b_lora_ens": "LoRA-Qwen (3 seeds)",
                 "qwen2.5-1.5b_yesno_zero": "untrained Qwen", "llm_llama70b_zero": "Llama-70B",
                 "llm_gptoss120b_zero": "gpt-oss-120b", "llm_llama70b_realdevshot": "Llama-70B, 2 real examples",
                 "llm_qwen2.5-1.5b_zero": "Qwen-1.5B JSON prompt"}

NAVY, DARK, SLATE, GREY, TEAL, AMBER = "#122538", "#243648", "#64748B", "#7D8A94", "#138A90", "#DEA548"
RED, LIGHT_TEAL, PROMPTED = "#B4473E", "#7FC6C9", "#2F4A6B"
TYPE_COL = {"CRITICAL": "#26715E", "HISTORY": "#B45B52", "RULED_OUT": "#C08A2E", "DONE_INPATIENT": "#8C5A9E",
            "INPATIENT_PLAN": "#3B6FB6", "OTHER": "#A9B4BE"}  # = deck_lib.LABEL_COLORS (OTHER a shade lighter for bars)
FAM_COL = {"trained": TEAL, "variant": LIGHT_TEAL, "control": GREY, "prompted": PROMPTED}
FAM_MARK = {"trained": "o", "variant": "o", "control": "s", "prompted": "D"}
FAM_NAME = {"trained": "trained on our synthetic notes", "variant": "trained variant", "control": "untrained control",
            "prompted": "prompted LLM"}
DIR_COL = {"a_better": TEAL, "b_better": RED, "no_significant_difference": GREY}


def _load_json(p: Path):
    try:
        return json.loads(p.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None


def _load_dir(d: Path) -> dict:
    return {p.stem: v for p in sorted(d.glob("*.json")) if (v := _load_json(p)) is not None} if d.is_dir() else {}


def _load_yaml(p: Path):
    try:
        import yaml
        return yaml.safe_load(p.read_text(encoding="utf-8"))
    except Exception:  # missing or unreadable configuration: callers use their defaults
        return None


@dataclass
class Row:
    name: str
    label: str
    short: str
    family: str
    m: dict          # metrics at the system's main operating point on the evaluation split
    pr_auc: float | None


class Inputs:
    """Every input of the final deck and its figures, loaded once from `root` (None = file missing). `analysis` replaces the
    final-analysis file (absolute, or relative to `root`), e.g. the dev dry run results/final/dev_dry_run/final_analysis.json."""

    def __init__(self, root=None, analysis=None):
        self.root = Path(root or ROOT).resolve()
        self.data = {k: _load_json(self.root / rel) for k, rel in REL.items()}
        self.analysis = Path(analysis) if analysis else self.root / REL["final"]
        if not self.analysis.is_absolute():
            self.analysis = self.root / self.analysis
        if analysis:
            self.data["final"] = _load_json(self.analysis)
        # midterm metrics: synthetic splits only. Real-test numbers of the final deck come from the final analysis (AI-panel
        # labels); the midterm's silver real-test entries are dropped here so that none can reach a slide by mistake.
        self.metrics = {k: {**v, "splits": {sp: m for sp, m in (v.get("splits") or {}).items() if not sp.startswith("real_")}}
                        for k, v in _load_dir(self.root / METRICS_DIR).items() if isinstance(v, dict)}
        self.explogs = _load_dir(self.root / EXPLOG_DIR)
        self.mock = (self.root / MOCK_MARKER).exists()
        self.cfg = _load_yaml(ROOT / "configs" / "final_analysis.yaml") or {}

    def __getitem__(self, key):
        return self.data.get(key)

    def has(self, key) -> bool:
        return self.data.get(key) is not None

    # ------------------------------------------------------------------ the final analysis
    @property
    def fa(self) -> dict | None:
        return self.data.get("final")

    @property
    def split(self) -> str:
        return (self.fa or {}).get("evaluation_split") or "real_test"

    @property
    def dry_run(self) -> bool:
        return bool(self.fa) and self.fa.get("mode") != "final"

    def system(self, name: str) -> dict | None:
        s = ((self.fa or {}).get("systems") or {}).get(name)
        return s if s and s.get("available") else None

    def systems(self) -> list[str]:
        names = list(((self.fa or {}).get("systems") or {}))
        return [n for n in ORDER if n in names] + [n for n in names if n not in ORDER]

    def family(self, name: str) -> str:
        s = ((self.fa or {}).get("systems") or {}).get(name) or {}
        if s.get("kind") == "pred_only":
            return "prompted"
        if name == "lora_twin":
            return "control"
        return "trained" if name in ("lora", "bert", "lora_best", "bert_best") else "variant"

    def variant_choice(self) -> dict:
        """{best_of system: {rule, labels, candidates {system: {pr_auc_real_dev}}, chosen}}: the final analysis' block or,
        before it exists, the registered dev-only record (results/final/variant_choice.json `details`)."""
        return (self.fa or {}).get("variant_choice") or dict((self["variant_record"] or {}).get("details") or {})

    def p3_choice(self) -> dict:
        """The registered primary-3 model choice {rule, candidates, chosen, ...}: the final analysis' block or the record."""
        return (self.fa or {}).get("primary_3_model_choice") or dict(self["p3_record"] or {})

    def chosen_variant(self, name: str) -> str | None:
        return (self.variant_choice().get(name) or {}).get("chosen")

    def label(self, name: str) -> str:
        base = DISPLAY.get(name, (None,))[0] or (((self.fa or {}).get("systems") or {}).get(name) or {}).get("label") or name
        ch = self.chosen_variant(name)
        return f"{base} ({VARIANT_TAG.get(ch, ch)})" if ch else base

    def short(self, name: str) -> str:
        base = DISPLAY.get(name, (None, None))[1] or self.label(name)
        ch = self.chosen_variant(name)
        return f"{base} ({VARIANT_TAG.get(ch, ch)})" if ch else base

    def op(self, name: str, split: str | None = None) -> dict | None:
        """Metrics at the main operating point: the real-dev threshold (scored systems) or the answers (prompted LLMs)."""
        s = self.system(name)
        ms = ((s or {}).get("metrics") or {}).get(split or self.split)
        if not ms:
            return None
        ops = ms.get("operating_points") or {}
        return ops.get("real_dev_threshold") or ops.get("answers")

    def pr_auc(self, name: str, split: str | None = None) -> float | None:
        s = self.system(name)
        return (((s or {}).get("metrics") or {}).get(split or self.split) or {}).get("pr_auc")

    def row(self, name: str) -> Row | None:
        m = self.op(name)
        if not m or m.get("f2") is None:
            return None
        return Row(name, self.label(name), self.short(name), self.family(name), m, self.pr_auc(name))

    def main_rows(self) -> list[Row]:
        """The systems of the headline figure: the registered systems, the final variants (unless the final variant is
        the v1 system itself) and the cross-fitted S systems."""
        out = []
        for n in MAIN_SET:
            if n.endswith("_best") and self.chosen_variant(n) in ("lora", "bert"):
                continue  # the final variant is v1: already shown
            r = self.row(n)
            if r:
                out.append(r)
        return out

    def baseline(self) -> str:
        return ((self.cfg.get("secondary") or {}).get("comparator")) or "llama"

    def primaries(self) -> list[dict]:
        return list((self.fa or {}).get("primary") or [])

    def primary(self, pid: str) -> dict | None:
        return next((p for p in self.primaries() if p.get("id") == pid), None)

    def secondary(self, a: str, b: str) -> dict | None:
        return next((r for r in (self.fa or {}).get("secondary") or [] if r.get("a") == a and r.get("b") == b), None)

    def panel(self, phase: str) -> dict | None:
        return self.data.get(f"panel_{phase}")

    def invariance_logs(self) -> list[dict]:
        return [v for v in self.explogs.values() if str(v.get("what", "")).startswith("batch-invariance check")]

    def v2_verdict(self) -> dict | None:
        """The registered data-v2 decision {result: "accepted" | "rejected", met, of, failed, pilots}, or None while there is
        none (a provisional pilot check is not a decision). Source: acceptance.json `decision` (a rejection on a pilot,
        gen.v2_acceptance) or, without it, the `overall` of a complete full-size check."""
        acc = self["v2"] or {}
        crit = acc.get("criteria") or []
        met, failed = sum(bool(x.get("pass")) for x in crit), [x["id"] for x in crit if x.get("pass") is False]
        dec = acc.get("decision") or {}
        npil = len(acc.get("pilot_history") or [])
        if dec.get("result"):
            r = str(dec["result"]).lower()
            return {"result": "rejected" if r.startswith("reject") else "accepted" if r.startswith("accept") else r,
                    "met": dec.get("met", met), "of": dec.get("of", len(crit)), "failed": list(dec.get("failed", failed)),
                    "pilots": npil}
        st = acc.get("v2_status")
        complete = st.get("complete", True) if isinstance(st, dict) else True
        if acc.get("label") != "pilot" and acc.get("overall") in ("PASS", "FAIL") and complete:
            return {"result": "accepted" if acc["overall"] == "PASS" else "rejected", "met": met, "of": len(crit),
                    "failed": failed, "pilots": npil}
        return None

    def v2_pilots(self) -> list[dict]:
        """The data-v2 pilots of acceptance.json `pilot_history`: {pilot, criteria {id: {v1, v2, pass}}, met, of, failed,
        prompt (prompt_version of the plan_summary.json next to the pilot's acceptance file), generated, kept}."""
        out = []
        for p in (self["v2"] or {}).get("pilot_history") or []:
            crit = p.get("criteria") or {}
            src = self.root / str(p["file"]) if p.get("file") else None
            acc = _load_json(src) if src else None
            plan = _load_json(src.parent / "plan_summary.json") if src else None
            st = (acc or {}).get("v2_status")
            out.append({"pilot": p.get("pilot"), "criteria": crit, "met": sum(bool(x.get("pass")) for x in crit.values()),
                        "of": len(crit), "failed": [k for k, x in crit.items() if x.get("pass") is False],
                        "prompt": (plan or {}).get("prompt_version") or ((plan or {}).get("v2") or {}).get("prompt_version"),
                        "generated": st.get("generated") if isinstance(st, dict) else None,
                        "kept": (((acc or {}).get("values") or {}).get("v2") or {}).get("n_notes")})
        return out

    def registrations(self) -> tuple[list[dict], int]:
        """The amendment registrations of the pre-registration log ({time, amendment, state}) and the number of external
        OpenTimestamps proofs (logs/registration/*.ots)."""
        p = self.root / PREREG_LOG
        out = []
        for ln in p.read_text(encoding="utf-8").splitlines() if p.exists() else []:
            m = re.match(r"(\d{4}-\d{2}-\d{2} \d{2}:\d{2})(?::\d{2})? IST amendment (\d+) registered", ln)
            if m:
                st = re.search(r"state: ([^;]*(?:;[^;]*?no [^;]*)*)", ln)
                out.append({"time": m.group(1), "amendment": int(m.group(2)), "state": st.group(1) if st else ""})
        d = self.root / REGISTRATION_DIR
        return out, len(list(d.glob("*.ots"))) if d.is_dir() else 0

    def test_reads(self) -> int | None:
        p = self.root / READ_LEDGER
        if not p.exists():
            return None
        n = 0
        for line in p.read_text(encoding="utf-8").splitlines():
            try:
                n += json.loads(line).get("label_set") in ("panel", "panel_r0maj")
            except ValueError:
                pass
        return n


# ----------------------------------------------------------------------------------------------------------- style
def _style() -> None:
    for f in ("Aptos.ttf", "Aptos-Bold.ttf", "Aptos-Italic.ttf"):
        p = Path.home() / "Library" / "Fonts" / f
        if p.exists():
            font_manager.fontManager.addfont(str(p))
    plt.rcParams.update({"font.family": ["Aptos", "DejaVu Sans"], "font.size": 12, "axes.titlesize": 13,
                         "axes.titleweight": "bold", "axes.titlecolor": NAVY, "axes.edgecolor": GREY,
                         "axes.labelcolor": DARK, "xtick.color": DARK, "ytick.color": DARK, "xtick.labelsize": 11.5,
                         "ytick.labelsize": 12, "legend.fontsize": 11, "legend.frameon": False,
                         "axes.spines.top": False, "axes.spines.right": False, "figure.dpi": 100, "savefig.dpi": 200})


def pct_label(x, nd: int = 0) -> str:
    """A share as a percentage; one decimal near 100% (and near 0%), so that 1,253 of 1,256 reads 99.8%, not 100%."""
    if x is None:
        return "—"
    v = 100 * x
    if 95 <= v < 100:
        nd = max(nd, 1)
    while nd < 3 and ((v < 100 and float(f"{v:.{nd}f}") >= 100) or (v > 0 and float(f"{v:.{nd}f}") <= 0)):
        nd += 1
    return f"{v:.{nd}f}%"


def _skip(path: Path) -> None:
    if path.exists():
        path.unlink()
    return None


def _save(fig, path: Path, inp: Inputs) -> Path:
    if inp.mock:
        fig.text(0.995, 0.995, "MOCK DATA", ha="right", va="top", fontsize=12, fontweight="bold", color=RED)
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path)
    plt.close(fig)
    return path


def _caption(fig, text: str, x: float = 0.01, y: float = 0.012, size: float = 10.5) -> None:
    """A source/caption line at the bottom, wrapped to the figure width."""
    width = int(fig.get_figwidth() * (1 - x) * 72 / (size * 0.47))
    fig.text(x, y, textwrap.fill(text, width), fontsize=size, color=SLATE, va="bottom", linespacing=1.25)


def _ci(m: dict, key: str):
    ci = (m.get("ci95") or {}).get(key)
    return ci if ci and None not in ci else None


def _n_label(inp: Inputs) -> str:
    fa = inp.fa or {}
    lab = ((fa.get("inputs") or {}).get("labels") or {}).get("test" if inp.split == "real_test" else "dev") or {}
    sp = (lab.get("splits") or {}).get(inp.split) or {}
    what = "real test" if inp.split == "real_test" else "real dev (DRY RUN, in-sample)"
    if sp.get("n_notes"):
        return f"{sp['n_notes']} {what} notes, {sp.get('n_critical', '?')} CRITICAL statements (AI-panel labels)"
    return f"{what} notes (AI-panel labels)"


def _fit_left(fig, ax, pad_in: float = 0.12, minimum: float = 0.08) -> None:
    """Move the left edge of the axes so that the longest y tick label fits inside the figure (and no further)."""
    fig.canvas.draw()
    r = fig.canvas.get_renderer()
    w = max((t.get_window_extent(r).width for t in ax.get_yticklabels() if t.get_text()), default=0)
    left = max(minimum, (w + ax.yaxis.get_tick_padding() * fig.dpi / 72) / fig.bbox.width + pad_in / fig.get_figwidth())
    fig.subplots_adjust(left=left)


def _place_labels(ax, pts: list[tuple[float, float, str, float]], fontsize: float = 11) -> None:
    """Annotate points (x, y, label, marker radius in points) without overlaps: for each point, the first of a few offsets
    whose box hits no marker and no label placed before; a thin leader line links every label to its point."""
    from matplotlib.text import Text
    from matplotlib.transforms import Bbox
    fig = ax.figure
    fig.canvas.draw()
    r = fig.canvas.get_renderer()
    px_per_pt = fig.dpi / 72
    placed = []
    for x, y, _, rad in pts:
        px, py = ax.transData.transform((x, y))
        k = (rad + 2) * px_per_pt
        placed.append(Bbox([[px - k, py - k], [px + k, py + k]]))
    for x, y, lab, rad in pts:
        d = rad + 5
        offsets = ((d, 2, "left"), (d, -d - 8, "left"), (-d, 2, "right"), (-d, -d - 8, "right"), (d, d + 6, "left"),
                   (-d, d + 6, "right"), (0, d + 6, "center"), (0, -d - 16, "center"), (d + 18, -d - 22, "left"),
                   (-d - 18, d + 16, "right"))
        for dx, dy, ha in offsets:
            t = ax.annotate(lab, (x, y), textcoords="offset points", xytext=(dx, dy), fontsize=fontsize, color=DARK, ha=ha,
                            arrowprops={"arrowstyle": "-", "color": GREY, "lw": 0.6, "shrinkA": 0, "shrinkB": rad})
            t.update_positions(r)
            bb = Text.get_window_extent(t, r).expanded(1.03, 1.08)  # the text alone, not its leader line
            inside = ax.bbox.contains(bb.x0, bb.y0) and ax.bbox.contains(bb.x1, bb.y1)
            if inside and not any(bb.overlaps(p) for p in placed):
                placed.append(bb)
                break
            t.remove()
        else:
            ax.annotate(lab, (x, y), textcoords="offset points", xytext=(d, 2), fontsize=fontsize, color=DARK)


# ---------------------------------------------------------------------------------------------------------- figures
def fig_main_results(inp: Inputs, out: Path, size=(12.0, 4.45)) -> Path | None:
    """F2, recall and precision of the headline systems with 95% note-level bootstrap intervals; best and baseline marked."""
    path = out / "fig_main_results.png"
    rows = sorted(inp.main_rows(), key=lambda r: -r.m["f2"])
    if not rows:
        return _skip(path)
    _style()
    best, base = rows[0].name, inp.baseline()
    base_m = inp.op(base)
    fig, axes = plt.subplots(1, 3, figsize=size, sharey=True)
    fig.subplots_adjust(left=0.235, right=0.985, top=0.8, bottom=0.2, wspace=0.08)
    for ax, (k, title) in zip(axes, (("f2", "F2 (primary metric)"), ("recall", "Recall"), ("precision", "Precision"))):
        for i, r in enumerate(rows):
            col = FAM_COL[r.family]
            v = r.m.get(k)
            if v is None:
                continue
            if r.name == best:
                ax.axhspan(i - 0.42, i + 0.42, color="#FBEFD9", zorder=0, lw=0)
            ci = _ci(r.m, k)
            if ci:
                ax.plot(ci, [i, i], color=col, lw=2.4, alpha=0.8, solid_capstyle="round", zorder=2)
            ax.plot([v], [i], marker=FAM_MARK[r.family], ms=8.5, color=col, mec="white", mew=1.0, zorder=3)
            ax.text((ci[1] if ci else v) + 0.025, i, f"{v:.2f}", va="center", fontsize=11.5, color=DARK,
                    fontweight="bold" if k == "f2" else "normal")
        if base_m and base_m.get(k) is not None:
            ax.axvline(base_m[k], color=SLATE, lw=1, ls=(0, (4, 3)), alpha=0.7, zorder=1)
        ax.set_xlim(0, 1.12)
        ax.set_xticks([0, 0.25, 0.5, 0.75, 1.0])
        ax.set_title(title, loc="left")
        ax.grid(axis="x", color="#E5EAEE", lw=0.8)
        ax.set_axisbelow(True)
    ours = next((r.name for r in rows if r.family in ("trained", "variant")), None)   # rows are sorted by F2
    tag = {best: "  ★ highest F2", base: " · baseline"}
    if ours and ours != best:
        tag[ours] = " · our main"
    labels = [r.label + tag.get(r.name, "") for r in rows]
    axes[0].set_yticks(range(len(rows)))
    axes[0].set_yticklabels(labels)
    for t, r in zip(axes[0].get_yticklabels(), rows):
        if r.name in tag:
            t.set_fontweight("bold")
    axes[0].set_ylim(len(rows) - 0.5, -0.5)
    fams = [f for f in ("trained", "variant", "control", "prompted") if any(r.family == f for r in rows)]
    handles = [Line2D([], [], marker=FAM_MARK[f], color=FAM_COL[f], ls="", ms=8, label=FAM_NAME[f]) for f in fams]
    handles.append(Line2D([], [], color=SLATE, ls=(0, (4, 3)), lw=1, label="baseline's value"))
    fig.legend(handles=handles, loc="upper left", bbox_to_anchor=(0.235, 0.985), ncol=len(handles), handletextpad=0.3,
               columnspacing=1.2)
    _caption(fig, f"{_n_label(inp)} · lines: 95% note-level bootstrap intervals · trained: threshold from real dev "
                  "notes; prompted: answers")
    _fit_left(fig, axes[0])
    return _save(fig, path, inp)


def _primary_rows(inp: Inputs) -> list[dict]:
    names = {"P1": "P1 LoRA − untrained Qwen", "P2": "P2 BERT − Llama-70B", "P3": "P3 look-alikes: with − without"}
    out = []
    for p in inp.primaries():
        lab = names.get(p.get("id"), p.get("id"))
        if p.get("id") == "P3" and p.get("a"):
            lab += f" ({'LoRA' if str(p['a']).startswith('lora') else 'BERT'})"
        out.append({"label": lab, "p": p})
    return out


def fig_primary_forest(inp: Inputs, out: Path, size=(12.0, 2.75)) -> Path | None:
    """The three registered primaries: A − B with the 98.33% (Bonferroni) note-level paired bootstrap interval."""
    path = out / "fig_primary_forest.png"
    rows = _primary_rows(inp)
    if not rows:
        return _skip(path)
    _style()
    level = (inp.fa.get("settings") or {}).get("primary_level", 1 - 0.05 / 3)
    fig, axes = plt.subplots(1, 3, figsize=size, sharey=True)
    fig.subplots_adjust(left=0.255, right=0.985, top=0.86, bottom=0.3, wspace=0.1)
    lim = 0.05
    for r in rows:
        for m in ("f2", "recall", "precision"):
            d = (((r["p"].get("result") or {}).get("delta") or {}).get(m) or {})
            for v in [d.get("value")] + list(d.get("ci_primary") or []):
                if v is not None:
                    lim = max(lim, abs(v))
    lim = math.ceil((lim + 0.06) * 10) / 10
    for ax, (m, title) in zip(axes, (("f2", "Δ F2 (decides)"), ("recall", "Δ recall (exploratory)"),
                                     ("precision", "Δ precision (exploratory)"))):
        for i, r in enumerate(rows):
            d = (((r["p"].get("result") or {}).get("delta") or {}).get(m))
            if not d:
                ax.text(0, i, "not available", ha="center", va="center", fontsize=11, color=SLATE, style="italic")
                continue
            lo, hi = d.get("ci_primary") or d.get("ci95")
            col = DIR_COL.get(r["p"].get("decision"), GREY) if m == "f2" else (TEAL if lo > 0 else (RED if hi < 0 else GREY))
            ax.plot([lo, hi], [i, i], color=col, lw=3.4, solid_capstyle="round")
            ax.plot([d["value"]], [i], "o", color=col, ms=8, mec="white", mew=1)
            ax.text(hi + lim * 0.04, i, f"{d['value']:+.2f}", ha="left", va="center", fontsize=11, color=DARK,
                    fontweight="bold" if m == "f2" else "normal")
        ax.axvline(0, color=GREY, lw=1, ls="--")
        ax.set_xlim(-lim, lim)
        ax.set_title(title, loc="left")
        ax.grid(axis="x", color="#E5EAEE", lw=0.8)
        ax.set_axisbelow(True)
    axes[0].set_yticks(range(len(rows)))
    axes[0].set_yticklabels([r["label"] for r in rows], fontweight="bold")
    axes[0].set_ylim(len(rows) - 0.5, -0.5)
    _caption(fig, f"A − B on {_n_label(inp)} · {100 * level:.2f}% intervals (Bonferroni, 3 primaries), note-level paired "
                  "bootstrap · teal: A better · red: B better · grey: no significant difference (not equivalence)")
    return _save(fig, path, inp)


def best_system(inp: Inputs) -> str | None:
    rows = inp.main_rows()
    return max(rows, key=lambda r: r.m["f2"]).name if rows else None


def fig_confusion_best(inp: Inputs, out: Path, size=(5.4, 4.3)) -> Path | None:
    """Reference type x decision of the best system (counts and row shares)."""
    path = out / "fig_confusion_best.png"
    best = best_system(inp)
    conf = (inp.op(best) or {}).get("confusion") if best else None
    if not conf:
        return _skip(path)
    _style()
    types = [t for t in TYPES if t in conf]
    fig, ax = plt.subplots(figsize=size)
    fig.subplots_adjust(left=0.36, right=0.97, top=0.7, bottom=0.03)
    for i, t in enumerate(types):
        c = conf[t]
        tot = c.get("pred_critical", 0) + c.get("pred_not_critical", 0)
        for j, k in enumerate(("pred_critical", "pred_not_critical")):
            n = c.get(k, 0)
            share = n / tot if tot else 0
            good = (t == "CRITICAL") == (k == "pred_critical")
            ax.add_patch(plt.Rectangle((j, i), 1, 1, color=TEAL if good else RED, alpha=0.12 + 0.75 * share, lw=0))
            sh = "<1%" if 0 < share < 0.005 else (">99%" if 0.995 < share < 1 else f"{100 * share:.0f}%")
            ax.text(j + 0.5, i + 0.5, f"{n:,}  ({sh})" if tot else "–", ha="center", va="center",
                    fontsize=11.5, color="white" if share > 0.55 else DARK)
    ax.set_xlim(0, 2)
    ax.set_ylim(len(types), 0)
    ax.set_xticks([0.5, 1.5])
    ax.set_xticklabels(["flagged CRITICAL", "not flagged"], fontsize=11.5)
    ax.xaxis.tick_top()
    ax.set_yticks([i + 0.5 for i in range(len(types))])
    ax.set_yticklabels([f"{TYPE_NAMES[t]} ({conf[t].get('pred_critical', 0) + conf[t].get('pred_not_critical', 0):,})"
                        for t in types])
    ax.tick_params(length=0)
    for s in ax.spines.values():
        s.set_visible(False)
    fig.text(0.02, 0.975, f"{inp.short(best)}: reference label × decision", ha="left", va="top", fontsize=13,
             fontweight="bold", color=NAVY)
    fig.text(0.02, 0.895, "rows: AI-panel label (n statements); cells: count (share of the row)", ha="left", va="top",
             fontsize=10.5, color=SLATE)
    return _save(fig, path, inp)


def fig_fp_by_type(inp: Inputs, out: Path, size=(6.6, 4.3)) -> Path | None:
    """False alarms of every headline system, stacked by the reference (look-alike) type."""
    path = out / "fig_fp_by_type.png"
    rows = [r for r in inp.main_rows() if r.m.get("fp_by_type")]
    if not rows:
        return _skip(path)
    _style()
    rows.sort(key=lambda r: r.m.get("fp", 0))
    fig, ax = plt.subplots(figsize=size)
    fig.subplots_adjust(left=0.25, right=0.97, top=0.79, bottom=0.14)
    for i, r in enumerate(rows):
        left = 0
        for t in LOOKALIKES:
            n = (r.m["fp_by_type"].get(t) or {}).get("fp", 0)
            if n:
                ax.barh(i, n, left=left, color=TYPE_COL[t], height=0.66, edgecolor="white", lw=0.6)
                left += n
        fpn = r.m.get("fp_per_note")
        ax.text(left, i, f"  {left:,}" + (f" ({fpn:.1f}/note)" if fpn is not None else ""), va="center", fontsize=11,
                color=DARK)
    ax.set_yticks(range(len(rows)))
    ax.set_yticklabels([r.short for r in rows])
    ax.set_xlabel("false alarms: statements wrongly flagged CRITICAL")
    ax.set_xlim(0, max(r.m.get("fp", 0) for r in rows) * 1.45 + 1)
    ax.grid(axis="x", color="#E5EAEE", lw=0.8)
    ax.set_axisbelow(True)
    fig.legend(handles=[Patch(color=TYPE_COL[t], label=TYPE_NAMES[t]) for t in LOOKALIKES], loc="upper left",
               bbox_to_anchor=(0.01, 0.995), ncol=3, columnspacing=1.0, handlelength=1.2, fontsize=11)
    _fit_left(fig, ax, minimum=0.25)   # long system names stay inside the figure
    return _save(fig, path, inp)


def key_systems(inp: Inputs) -> list[str]:
    """The systems the interpretation discusses: the best headline system, the best trained one and the baseline."""
    rows = inp.main_rows()
    if not rows:
        return []
    trained = [r for r in rows if r.family in ("trained", "variant")]
    names = [max(rows, key=lambda r: r.m["f2"]).name, max(trained, key=lambda r: r.m["f2"]).name if trained else None,
             inp.baseline()]
    return [n for i, n in enumerate(names) if n and n not in names[:i] and inp.row(n)]


def fig_recall_by_subtype(inp: Inputs, out: Path, size=(6.1, 3.58), names=None,
                          fname: str = "fig_recall_by_subtype.png", by_subtype: bool = False) -> Path | None:
    """Recall per CRITICAL subtype of every headline system (or of `names`): systems as rows and subtypes as columns, or,
    with `by_subtype` (few systems, narrow slot), subtypes as rows; cells empty where the subtype has no statement."""
    path = out / fname
    rows = [r for r in inp.main_rows() if r.m.get("recall_by_subtype") and (names is None or r.name in names)]
    if names:
        rows.sort(key=lambda r: names.index(r.name))
    if not rows:
        return _skip(path)
    _style()
    subs = [s for s in SUBTYPES if any((r.m["recall_by_subtype"].get(s) or {}).get("n") for r in rows)]
    ns = {s: max((r.m["recall_by_subtype"].get(s) or {}).get("n", 0) for r in rows) for s in subs}
    fig, ax = plt.subplots(figsize=size)
    fig.subplots_adjust(left=0.235, right=0.99, top=0.84 if by_subtype else 0.76 if len(rows) > 4 else 0.7, bottom=0.03)
    cmap = matplotlib.colormaps["BuGn"]
    for i, r in enumerate(rows):
        for j, s in enumerate(subs):
            v = (r.m["recall_by_subtype"].get(s) or {}).get("recall")
            if v is None:
                continue
            x, y = (i, j) if by_subtype else (j, i)
            ax.add_patch(plt.Rectangle((x, y), 1, 1, color=cmap(0.15 + 0.75 * v), lw=0.8, ec="white"))
            ax.text(x + 0.5, y + 0.5, f"{v:.2f}", ha="center", va="center", fontsize=11, color="white" if v > 0.6 else DARK)
    sub_labels = [f"{SUBTYPE_NAMES[s]} (n = {ns[s]})" if by_subtype else f"{SUBTYPE_NAMES[s].replace(' ', chr(10), 1)}\nn = {ns[s]}"
                  for s in subs]
    cols, lines = (rows, subs) if by_subtype else (subs, rows)
    ax.set_xlim(0, len(cols))
    ax.set_ylim(len(lines), 0)
    ax.set_xticks([j + 0.5 for j in range(len(cols))])
    ax.set_xticklabels([r.short for r in rows] if by_subtype else sub_labels, fontsize=11)
    ax.xaxis.tick_top()
    ax.set_yticks([i + 0.5 for i in range(len(lines))])
    ax.set_yticklabels(sub_labels if by_subtype else [r.short for r in rows])
    ax.tick_params(length=0)
    for s in ax.spines.values():
        s.set_visible(False)
    _fit_left(fig, ax, minimum=0.12)
    return _save(fig, path, inp)


def fig_recall_by_subtype_key(inp: Inputs, out: Path) -> Path | None:
    """The interpretation slide's version: recall per subtype of the best system, the best trained one and the baseline."""
    return fig_recall_by_subtype(inp, out, size=(5.2, 3.05), names=key_systems(inp), fname="fig_recall_by_subtype_key.png",
                                 by_subtype=True)


PANEL_SEGS = (("panel:unanimous_r0", "unanimous in round 0", TEAL), ("panel:consensus_r1", "consensus, round 1", "#4FA9AD"),
              ("panel:consensus_r2", "round 2", LIGHT_TEAL), ("panel:consensus_r3", "round 3", "#B9E0E1"),
              ("panel:majority", "majority vote", AMBER), ("panel:majority_tiebreak", "tie-break", RED))
PHASE_NAMES = {"syn": "synthetic", "dev": "real dev", "test": "real test"}


def fig_panel(inp: Inputs, out: Path, size=(7.4, 4.48)) -> Path | None:
    """AI judge panel: round-0 agreement, how the final labels were decided, and the synthetic validation against labels
    known by construction."""
    path = out / "fig_panel.png"
    phases = [(p, inp.panel(p)) for p in ("syn", "dev", "test") if inp.panel(p)]
    if not phases:
        return _skip(path)
    _style()
    fig = plt.figure(figsize=size)
    gs = fig.add_gridspec(2, 2, width_ratios=[1.05, 1], left=0.15, right=0.975, top=0.9, bottom=0.235, hspace=1.0,
                          wspace=0.6)
    ylab = [PHASE_NAMES[p] for p, _ in phases]
    # (a) round-0 unanimity
    ax = fig.add_subplot(gs[0, 0])
    for i, (_, s) in enumerate(phases):
        u6, u2 = s["round0"]["unanimous_6way"]["rate"] or 0, s["round0"]["unanimous_binary"]["rate"] or 0
        ax.barh(i - 0.19, u6, 0.36, color=TEAL)
        ax.barh(i + 0.19, u2, 0.36, color=NAVY)
        ax.text(u6 + 0.02, i - 0.19, pct_label(u6), va="center", fontsize=11)
        ax.text(u2 + 0.02, i + 0.19, pct_label(u2), va="center", fontsize=11)
    ax.set_yticks(range(len(phases)))
    ax.set_yticklabels(ylab, fontsize=11)
    ax.set_ylim(len(phases) - 0.45, -0.55)
    ax.set_xlim(0, 1.3)
    ax.set_xticks([0, 0.5, 1])
    ax.set_xticklabels(["0", "50%", "100%"])
    ax.set_title("Round 0: all five judges agree", loc="left", fontsize=12)
    ax.legend(handles=[Patch(color=TEAL, label="same label (6 types)"), Patch(color=NAVY, label="same CRITICAL vs not")],
              loc="upper left", bbox_to_anchor=(-0.3, -0.2), ncol=2, fontsize=10.5, handlelength=1, columnspacing=0.8)
    # (b) how the final label was decided
    ax = fig.add_subplot(gs[1, 0])
    for i, (_, s) in enumerate(phases):
        src = (s.get("resolution") or {}).get("by_source") or {}
        tot = sum(src.values()) or 1
        left = 0
        for key, _, col in PANEL_SEGS:
            v = src.get(key, 0) / tot
            if v:
                ax.barh(i, v, left=left, color=col, height=0.62, edgecolor="white", lw=0.5)
                left += v
    ax.set_yticks(range(len(phases)))
    ax.set_yticklabels(ylab, fontsize=11)
    ax.set_ylim(len(phases) - 0.5, -0.5)
    ax.set_xlim(0, 1)
    ax.set_xticks([0, 0.5, 1])
    ax.set_xticklabels(["0", "50%", "100%"])
    ax.set_title("Final label decided by", loc="left", fontsize=12)
    present = [(lab, col) for key, lab, col in PANEL_SEGS
               if any(((s.get("resolution") or {}).get("by_source") or {}).get(key) for _, s in phases)]
    ncol = 3 if len(present) > 4 else 2
    rows_ = -(-len(present) // ncol)
    order = [present[r * ncol + k] for k in range(ncol) for r in range(rows_) if r * ncol + k < len(present)]
    ax.legend(handles=[Patch(color=c, label=lab) for lab, c in order], loc="upper left", bbox_to_anchor=(-0.3, -0.24),
              ncol=ncol, fontsize=10.5, handlelength=1, columnspacing=0.7)   # reads row by row
    # (c) synthetic validation
    ax = fig.add_subplot(gs[:, 1])
    syn = inp.panel("syn")
    if syn:
        ref = syn["reference"]
        items = [("panel (final)", ref["final"]), ("round-0 majority", ref["r0_majority"])]
        items += [(ROLE_SHORT[j], ref["judges_round0"][j]) for j in JUDGES if j in ref.get("judges_round0", {})]
        ax.axhspan(-0.45, 0.45, color="#FBEFD9", zorder=0, lw=0)
        for i, (_, c) in enumerate(items):
            k = c["critical"]
            for key, col, mk in (("recall", TEAL, "o"), ("precision", NAVY, "D")):
                if k.get(key) is not None:
                    ax.plot([k[key]], [i], mk, color=col, ms=9 if i else 10.5, mec="white", mew=1, zorder=3)
        ax.set_yticks(range(len(items)))
        ax.set_yticklabels([lab for lab, _ in items], fontsize=11)
        ax.set_ylim(len(items) - 0.5, -0.5)
        vals = [x for _, c in items for x in (c["critical"].get("recall"), c["critical"].get("precision")) if x is not None]
        ax.set_xlim(max(0.0, math.floor(min(vals + [0.8]) * 10) / 10 - 0.05), 1.02)
        ax.grid(axis="x", color="#E5EAEE", lw=0.8)
        ax.set_axisbelow(True)
        ax.set_title("Synthetic notes: CRITICAL vs\nlabels known by construction", loc="left", fontsize=12)
        ax.legend(handles=[Line2D([], [], marker="o", color=TEAL, ls="", label="recall"),
                           Line2D([], [], marker="D", color=NAVY, ls="", label="precision")],
                  loc="upper left", bbox_to_anchor=(-0.05, -0.06), ncol=2, fontsize=10.5)
    else:
        ax.axis("off")
        ax.text(0.5, 0.5, "synthetic validation\nnot finalized yet", ha="center", va="center", color=SLATE, fontsize=12)
    n = ", ".join(f"{PHASE_NAMES[p]} {s.get('n_statements', 0):,}" for p, s in phases)
    _caption(fig, f"statements: {n}", size=10.5)
    return _save(fig, path, inp)


def _seed_of(folder: str) -> str:
    m = re.search(r"_s(\d+)(?:@|$)", folder)
    return m.group(1) if m else "13"   # repository convention: the v1 seed-13 runs carry no seed suffix


def seed_points(inp: Inputs) -> dict[str, list[tuple[str, float]]]:
    """{ensemble: [(seed, F2), ...]} from per-seed `scored` systems whose single prediction folder is a member of the
    ensemble (final_analysis.json reports ensembles; per-seed systems exist only if the configuration lists them)."""
    out = {}
    systems = (inp.fa or {}).get("systems") or {}
    for e in ("lora", "bert"):
        es = inp.system(e)
        if not es or es.get("kind") != "ensemble":
            continue
        pts = []
        for d in es.get("prediction_dirs") or []:
            for n, s in systems.items():
                if n != e and s.get("available") and s.get("kind") == "scored" and s.get("prediction_dirs") == [d]:
                    m = inp.op(n)
                    if m and m.get("f2") is not None:
                        pts.append((_seed_of(d), m["f2"]))
                    break
        if pts:
            out[e] = pts
    return out


def fig_seed_variation(inp: Inputs, out: Path, size=(5.6, 3.3)) -> Path | None:
    """F2 of every seed (dots) and of the registered seed ensemble (bar) on the evaluation split."""
    path = out / "fig_seed_variation.png"
    pts = seed_points(inp)
    if not pts:
        return _skip(path)
    _style()
    fig, ax = plt.subplots(figsize=size)
    fig.subplots_adjust(left=0.24, right=0.96, top=0.93, bottom=0.31)
    names = list(pts)
    for i, e in enumerate(names):
        ens = (inp.op(e) or {}).get("f2")
        if ens is not None:
            ax.plot([ens, ens], [i - 0.38, i + 0.38], color=NAVY, lw=3, solid_capstyle="butt", zorder=2)
        for k, (seed, v) in enumerate(pts[e]):
            y = i + (k - (len(pts[e]) - 1) / 2) * 0.24
            ax.plot([v], [y], "o", color=TEAL, ms=8.5, mec="white", zorder=3)
            ens_v = (inp.op(e) or {}).get("f2")
            right = ens_v is None or v >= ens_v or (ens_v - v) > 0.05   # keep the label clear of the ensemble bar
            ax.text(v, y, f"   s{seed}" if right else f"s{seed}   ", va="center", fontsize=10.5, color=SLATE,
                    ha="left" if right else "right")
    ax.set_yticks(range(len(names)))
    ax.set_yticklabels([inp.short(e) for e in names])
    ax.set_ylim(len(names) - 0.5, -0.5)
    allv = [v for e in names for _, v in pts[e]] + [(inp.op(e) or {}).get("f2") or 0 for e in names]
    ax.set_xlim(max(0, min(allv) - 0.08), min(1.05, max(allv) + 0.12))
    ax.set_xlabel("F2")
    ax.grid(axis="x", color="#E5EAEE", lw=0.8)
    ax.legend(handles=[Line2D([], [], marker="o", color=TEAL, ls="", label="one seed"),
                       Line2D([], [], color=NAVY, lw=3, label="seed ensemble (registered)")],
              loc="upper left", bbox_to_anchor=(-0.3, -0.3), ncol=2, fontsize=10.5)
    return _save(fig, path, inp)


def latency_rows(inp: Inputs) -> list[dict]:
    lat = inp["latency"] or {}
    out = []
    for s in lat.get("systems") or []:
        if s.get("error") or not s.get("timed"):
            continue
        name = s["system"]
        sysname = LATENCY_TO_SYSTEM.get(name)
        m = inp.op(sysname) if sysname else None
        peak, disk = (s.get("memory") or {}).get("peak_bytes"), (s.get("disk") or {}).get("weights_bytes")
        out.append({"latency_name": name, "system": sysname, "label": LATENCY_NAMES.get(name, name),
                    "s_per_note": s["timed"].get("seconds_per_note"), "stmt_per_s": s["timed"].get("statements_per_second"),
                    "peak_gib": peak / 2 ** 30 if isinstance(peak, (int, float)) else None,
                    "disk_gib": disk / 2 ** 30 if isinstance(disk, (int, float)) else None,
                    "load_s": s.get("load_seconds"), "setup_s": s.get("setup_seconds"),
                    "f2": m.get("f2") if m else None, "family": inp.family(sysname) if sysname else "trained",
                    "device": s.get("device"), "precision": s.get("precision")})
    return out


def fig_latency_vs_f2(inp: Inputs, out: Path, size=(6.6, 4.3)) -> Path | None:
    """Seconds per note (log scale) against F2 of the registered final systems; marker area ~ peak memory."""
    path = out / "fig_latency_vs_f2.png"
    rows = [r for r in latency_rows(inp) if r["f2"] is not None and r["s_per_note"]]
    if not rows:
        return _skip(path)
    _style()
    fig, ax = plt.subplots(figsize=size)
    fig.subplots_adjust(left=0.12, right=0.97, top=0.87, bottom=0.24)
    area = {r["label"]: 36 + 5 * (r["peak_gib"] or 1) for r in rows}
    for r in rows:
        ax.scatter([r["s_per_note"]], [r["f2"]], s=area[r["label"]], color=FAM_COL[r["family"]], alpha=0.85,
                   edgecolor="white", lw=1, marker=FAM_MARK[r["family"]], zorder=3)
    ax.set_xscale("log")
    ax.xaxis.set_major_formatter(matplotlib.ticker.FuncFormatter(lambda v, _: f"{v:g}"))
    xs, ys = [r["s_per_note"] for r in rows], [r["f2"] for r in rows]
    ax.set_xlim(min(xs) / 2.5, max(xs) * 8)
    ax.set_ylim(max(0, min(ys) - 0.12), min(1.0, max(ys) + 0.12))
    ax.set_xlabel("seconds per note (log scale)")
    ax.set_ylabel("F2 (real test)" if inp.split == "real_test" else "F2 (real dev, dry run)")
    ax.grid(color="#E5EAEE", lw=0.8)
    ax.set_axisbelow(True)
    _place_labels(ax, sorted(((r["s_per_note"], r["f2"], r["label"], math.sqrt(area[r["label"]]) / 2) for r in rows),
                             key=lambda p: (-p[1], p[0])))
    fams = [f for f in ("trained", "control", "prompted") if any(r["family"] == f for r in rows)]
    ax.legend(handles=[Line2D([], [], marker=FAM_MARK[f], color=FAM_COL[f], ls="", ms=8, label=FAM_NAME[f]) for f in fams],
              loc="lower left", bbox_to_anchor=(-0.02, 1.0), ncol=len(fams), fontsize=10.5, columnspacing=0.8)
    hw = ((inp["latency"] or {}).get("hardware") or {}).get("string") or "local hardware"
    _caption(fig, f"marker area ~ peak memory · up and left is better · {hw.split(',')[0]}, one note at a time")
    return _save(fig, path, inp)


V2_PANELS = (("C1", "post_discharge_cue_on_critical", "rate", "Post-discharge cue\non CRITICAL", True),
             ("C2", "inpatient_cue_on_inpatient_plan", "rate", "In-hospital cue on\nIN-HOSPITAL PLAN", True),
             ("C3", "planted_inpatient_plan_per_critical", "value", "In-hospital plans\nper CRITICAL", False),
             ("C4", None, None, "Median note length\n(words)", False))


def v2_values(inp: Inputs) -> dict | None:
    """{criterion: {v1, v2, real, threshold, pass}} from the acceptance file (C1-C4 plotted; C5, C6 in the table)."""
    acc = inp["v2"]
    if not acc:
        return None
    vals = acc.get("values") or {}
    crit = {c["id"]: c for c in acc.get("criteria") or []}
    real = vals.get("real") or {}
    rl = real.get("real_dev_silver_labels") or {}
    out = {}
    for cid, key, sub, _, _ in V2_PANELS:
        c = crit.get(cid) or {}
        if cid == "C4":
            r = (real.get("length_real_dev_plus_pool") or {}).get("median")
        elif cid == "C3":
            r = (rl.get("inpatient_plan_per_critical_all") or {}).get("value")
        else:
            r = (rl.get(key) or {}).get(sub)
        out[cid] = {"v1": c.get("v1"), "v2": c.get("v2"), "real": r, "threshold": c.get("threshold"), "pass": c.get("pass")}
    return out


def fig_v2_cues(inp: Inputs, out: Path, size=(6.4, 4.4)) -> Path | None:
    """Data v1 vs data v2 vs the real reference on the four plotted acceptance criteria (threshold lines dashed)."""
    path = out / "fig_v2_cues.png"
    vals = v2_values(inp)
    if not vals or all(v["v1"] is None for v in vals.values()):
        return _skip(path)
    _style()
    fig, axes = plt.subplots(2, 2, figsize=size)
    fig.subplots_adjust(left=0.04, right=0.98, top=0.78, bottom=0.08, hspace=0.95, wspace=0.25)
    cols = {"v1": "#A9B4BE", "v2": TEAL, "real": NAVY}
    v2_name = "v2 pilot" if (inp["v2"] or {}).get("label") == "pilot" else "data v2"   # the values of the last pilot
    for ax, (cid, _, _, title, pct) in zip(axes.flat, V2_PANELS):
        v = vals[cid]
        bars = [("v1", v["v1"]), ("v2", v["v2"]), ("real", v["real"])]
        top = max([b for _, b in bars if b is not None] + [v["threshold"] or 0]) * 1.3
        for x, (lab, b) in enumerate(bars):
            if b is None:
                ax.text(x, top * 0.05, "pending", ha="center", va="bottom", fontsize=10.5, color=SLATE, style="italic")
                continue
            ax.bar(x, b, 0.66, color=cols[lab])
            ax.text(x, b + top * 0.03, f"{100 * b:.0f}%" if pct else (f"{b:.0f}" if b >= 10 else f"{b:.2f}"), ha="center",
                    fontsize=10.5, color=DARK)
        if v["threshold"] is not None:
            ax.axhline(v["threshold"], color=AMBER, lw=1.6, ls="--")
        ax.set_ylim(0, top)
        ax.set_xticks(range(3))
        ax.set_xticklabels(["data v1", v2_name, "real"], fontsize=11)
        ax.set_yticks([])
        ax.spines["left"].set_visible(False)
        ax.set_title(f"{cid}: {title}", loc="left", fontsize=11.5)
    fig.legend(handles=[Line2D([], [], color=AMBER, ls="--", lw=1.6, label="pre-registered acceptance threshold")],
               loc="upper left", bbox_to_anchor=(0.03, 0.995), fontsize=10.5)
    return _save(fig, path, inp)


STAGE2_SETTINGS = (("oracle", "gold list", NAVY), ("e2e:bioclinicalbert", "BERT list", TEAL),
                   ("e2e:qwen2.5-1.5b_lora", "LoRA list", LIGHT_TEAL))
STAGE2_DETECTORS = (("lexical", "Lexical match"), ("embedding", "Embedding match"), ("llm", "LLM judge"))


def stage2_rows(inp: Inputs) -> list[dict]:
    res = inp["stage2"]
    if not res:
        return []
    mets = {d: ((res.get("detector_a") or {}).get("metrics") or {}).get(d) for d in ("lexical", "embedding")}
    if (res.get("detector_b") or {}).get("metrics"):
        mets["llm"] = res["detector_b"]["metrics"]
    rows = []
    for det, dname in STAGE2_DETECTORS:
        for st, sname, col in STAGE2_SETTINGS:
            m = ((mets.get(det) or {}).get(st) or {}).get("test")
            if m:
                rows.append({"detector": det, "detector_name": dname, "setting": st, "setting_name": sname, "color": col,
                             "m": m})
    return rows


def fig_stage2(inp: Inputs, out: Path, size=(7.6, 3.9)) -> Path | None:
    """Stage 2 on the synthetic test-split letters: omission recall and false alarms per letter (95% CIs)."""
    path = out / "fig_stage2.png"
    rows = stage2_rows(inp)
    if not rows:
        return _skip(path)
    _style()
    fig, axes = plt.subplots(1, 2, figsize=size, sharey=True)
    fig.subplots_adjust(left=0.3, right=0.98, top=0.9, bottom=0.2, wspace=0.1)
    fa_hi = max(((r["m"].get("ci95") or {}).get("fa_per_letter") or [0, r["m"].get("fa_per_letter") or 0])[1] for r in rows)
    for ax, (k, title, xmax) in zip(axes, (("recall", "Omissions caught (recall)", 1.18),
                                           ("fa_per_letter", "False alarms per letter", fa_hi * 1.45 + 0.02))):
        for i, r in enumerate(rows):
            v = r["m"].get(k)
            if v is None:
                continue
            ci = (r["m"].get("ci95") or {}).get(k)
            if ci:
                ax.plot(ci, [i, i], color=r["color"], lw=2.4, solid_capstyle="round")
            ax.plot([v], [i], "o", color=r["color"], ms=8, mec="white")
            ax.text((ci[1] if ci else v) + xmax * 0.02, i, f"{v:.2f}", va="center", fontsize=10.5, color=DARK)
        for g in range(1, len(STAGE2_DETECTORS)):
            ax.axhline(g * len(STAGE2_SETTINGS) - 0.5, color="#D5DDE3", lw=0.8)
        ax.set_xlim(0, xmax)
        ax.set_title(title, loc="left", fontsize=12)
        ax.grid(axis="x", color="#E5EAEE", lw=0.8)
        ax.set_axisbelow(True)
    axes[0].set_yticks(range(len(rows)))
    axes[0].set_yticklabels([f"{r['detector_name']} · {r['setting_name']}" for r in rows], fontsize=11)
    axes[0].set_ylim(len(rows) - 0.5, -0.5)
    n = rows[0]["m"]
    _caption(fig, f"synthetic test-split letters ({n.get('n_letters', '?')} letters, {n.get('n_omitted', '?')} omitted "
                  "recommendations; labels by construction) · gold list = the note's true recommendations; BERT / LoRA "
                  "list = what Stage 1 flagged · 95% note-level bootstrap")
    return _save(fig, path, inp)


FIGURES = {"main_results": fig_main_results, "primary_forest": fig_primary_forest, "confusion_best": fig_confusion_best,
           "fp_by_type": fig_fp_by_type, "recall_by_subtype": fig_recall_by_subtype,
           "recall_by_subtype_key": fig_recall_by_subtype_key, "panel": fig_panel,
           "seed_variation": fig_seed_variation, "latency_vs_f2": fig_latency_vs_f2, "v2_cues": fig_v2_cues,
           "stage2": fig_stage2}


def make_all(inp: Inputs, out: Path = OUT) -> dict[str, Path | None]:
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    return {k: f(inp, out) for k, f in FIGURES.items()}


# ------------------------------------------------------------------------------------------------------------ mock data
# A complete FAKE input tree (round, obviously invented numbers) that follows the documented schemas: the final-analysis
# runner's module docstring, consulttrace.eval.latency, consulttrace.panel.stats, consulttrace.gen.v2_acceptance and
# consulttrace.stage2.run. It exists to develop the layout and to test the deck before any real result exists; with the
# marker file every slide and figure built from it carries a MOCK mark. Never copy it into results/.
_MOCK_NOTE = "FAKE NUMBERS for layout tests (consulttrace.report.final_figures.write_mock); not a result."
_MOCK_SYSTEMS = {  # name: (kind, F2, recall, precision, real_dev PR-AUC, prediction folders)
    "lora": ("ensemble", 0.60, 0.80, 0.30, 0.50, [f"qwen2.5-1.5b_lora_fp32_s{s}@realdev" for s in (13, 14, 15)]),
    "lora_twin": ("scored", 0.50, 0.70, 0.20, 0.40, ["qwen2.5-1.5b_yesno_zero_fp32@realdev"]),
    "bert": ("ensemble", 0.50, 0.60, 0.30, 0.40, ["bioclinicalbert@realdev", "bioclinicalbert_s14@realdev",
                                                  "bioclinicalbert_s15@realdev"]),
    "llama": ("pred_only", 0.60, 0.60, 0.60, None, ["llm_llama70b_zero"]),
    "gptoss": ("pred_only", 0.70, 0.70, 0.60, None, ["llm_gptoss120b_zero"]),
    "llama_realdev_shot": ("pred_only", 0.60, 0.70, 0.40, None, ["llm_llama70b_realdevshot"]),
    "lora_lookalikes_with": ("ensemble", 0.60, 0.80, 0.30, 0.50, [f"lora_Lwith_v1_s{s}@realdev" for s in (13, 14, 15)]),
    "lora_lookalikes_without": ("ensemble", 0.50, 0.80, 0.20, 0.40, [f"lora_Lwithout_v1_s{s}@realdev" for s in (13, 14, 15)]),
    "bert_lookalikes_with": ("ensemble", 0.50, 0.60, 0.30, 0.40, [f"bert_Lwith_v1_s{s}@realdev" for s in (13, 14, 15)]),
    "bert_lookalikes_without": ("ensemble", 0.50, 0.70, 0.20, 0.30, [f"bert_Lwithout_v1_s{s}@realdev" for s in (13, 14, 15)]),
    "bert_T1": ("ensemble", 0.50, 0.60, 0.30, 0.40, [f"bert_T1ls_v1_s{s}@realdev" for s in (13, 14, 15)]),
    "bert_T2": ("ensemble", 0.60, 0.70, 0.30, 0.50, [f"bert_T2hn_v1_s{s}@realdev" for s in (13, 14, 15)]),
    "lora_T1": ("ensemble", 0.60, 0.80, 0.30, 0.50, [f"lora_T1ep2_v1_s{s}@realdev" for s in (13, 14, 15)]),
    "lora_T2": ("ensemble", 0.60, 0.80, 0.40, 0.50, [f"lora_T2os_v1_s{s}@realdev" for s in (13, 14, 15)]),
    "bert_S": ("crossfit", 0.60, 0.70, 0.40, 0.50, [f"bert_S_f{k}_s{s}@realdev" for k in (1, 2) for s in (13, 14, 15)]),
    "lora_S": ("crossfit", 0.70, 0.80, 0.50, 0.60, [f"lora_S_f{k}_s{s}@realdev" for k in (1, 2) for s in (13, 14, 15)]),
    "bert_D": ("ensemble", 0.60, 0.70, 0.40, 0.50, [f"bert_D_s{s}@realdev" for s in (13, 14, 15)]),
    "lora_D": ("ensemble", 0.60, 0.80, 0.40, 0.50, [f"lora_D_s{s}@realdev" for s in (13, 14, 15)]),
    "bert_R1": ("ensemble", 0.50, 0.60, 0.30, 0.40, [f"bert_R1_s{s}@realdev" for s in (13, 14, 15)]),
    "bert_R2": ("ensemble", 0.50, 0.60, 0.30, 0.40, [f"bert_R2_s{s}@realdev" for s in (13, 14, 15)]),
    "lora_R1": ("ensemble", 0.60, 0.80, 0.30, 0.50, [f"lora_R1_s{s}@realdev" for s in (13, 14, 15)]),
    "lora_R2": ("ensemble", 0.60, 0.80, 0.30, 0.50, [f"lora_R2_s{s}@realdev" for s in (13, 14, 15)]),
    # per-seed systems (only if the configuration lists them): the seed-variation figure
    "lora_s13": ("scored", 0.60, 0.80, 0.30, 0.50, ["qwen2.5-1.5b_lora_fp32_s13@realdev"]),
    "lora_s14": ("scored", 0.50, 0.70, 0.30, 0.40, ["qwen2.5-1.5b_lora_fp32_s14@realdev"]),
    "lora_s15": ("scored", 0.50, 0.80, 0.20, 0.40, ["qwen2.5-1.5b_lora_fp32_s15@realdev"]),
    "bert_s13": ("scored", 0.40, 0.60, 0.20, 0.40, ["bioclinicalbert@realdev"]),
    "bert_s14": ("scored", 0.50, 0.60, 0.30, 0.40, ["bioclinicalbert_s14@realdev"]),
    "bert_s15": ("scored", 0.50, 0.70, 0.30, 0.40, ["bioclinicalbert_s15@realdev"]),
}
_MOCK_ALIAS = {"bert_R0": "bert", "lora_R0": "lora", "bert_best": "bert_T2", "lora_best": "lora_T1"}
# registered as "only if compute allows": the mock reports it as not run, as the final analysis would
_MOCK_UNAVAILABLE = {"lora_D": "prediction folder(s) not found: ['lora_D_s13@realdev', 'lora_D_s14@realdev', "
                                "'lora_D_s15@realdev']"}
_MOCK_NT = {"HISTORY": 600, "RULED_OUT": 50, "DONE_INPATIENT": 150, "INPATIENT_PLAN": 200, "OTHER": 1900}
_MOCK_FP_SHARE = {"INPATIENT_PLAN": 0.5, "OTHER": 0.2, "HISTORY": 0.15, "DONE_INPATIENT": 0.1, "RULED_OUT": 0.05}
_MOCK_SUB_N = {"MED_START": 30, "MED_CHANGE": 20, "FOLLOW_UP_TEST": 20, "FOLLOW_UP_VISIT": 15, "MONITORING": 10,
               "RESTRICTION": 5}


def _w(root: Path, rel: str, obj) -> None:
    p = root / rel
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps(obj, indent=1) + "\n", encoding="utf-8")


def _band(v, h=0.1):
    return [round(max(0.0, v - h), 4), round(min(1.0, v + h), 4)]


def _mock_metrics(f2, r, p, pr_auc, n_notes=60, n_stmt=3000, n_crit=100) -> dict:
    tp = round(r * n_crit)
    fp = round(tp * (1 - p) / p) if p else 0
    fpt = {t: round(fp * s) for t, s in _MOCK_FP_SHARE.items()}
    fpt["OTHER"] += fp - sum(fpt.values())
    subs = {}
    for k, (s, n) in enumerate(_MOCK_SUB_N.items()):
        rec = min(1.0, max(0.0, round(r + (0.1, 0.0, -0.1, 0.1, -0.2, 0.0)[k], 2)))
        subs[s] = {"n": n, "tp": round(rec * n), "recall": rec, "ci95": _band(rec, 0.15)}
    conf = {"CRITICAL": {"pred_critical": tp, "pred_not_critical": n_crit - tp}}
    conf.update({t: {"pred_critical": fpt[t], "pred_not_critical": _MOCK_NT[t] - fpt[t]} for t in _MOCK_NT})
    return {"n_statements": n_stmt, "n_critical": n_crit, "n_pred_critical": tp + fp, "tp": tp, "fp": fp, "fn": n_crit - tp,
            "precision": p, "recall": r, "f1": round(2 * p * r / (p + r), 4), "f2": f2, "pr_auc": pr_auc,
            "fp_by_type": {t: {"fp": fpt[t], "n": _MOCK_NT[t], "rate": fpt[t] / _MOCK_NT[t],
                               "ci95": _band(fpt[t] / _MOCK_NT[t], 0.05)} for t in _MOCK_NT},
            "n_notes": n_notes, "note_complete_capture": 0.5, "fp_per_note": fp / n_notes,
            "ci95": {"recall": _band(r), "precision": _band(p), "f1": _band(2 * p * r / (p + r)), "f2": _band(f2)},
            "f3": f2, "n_notes_with_critical": 50, "n_notes_complete": 25, "recall_by_subtype": subs, "confusion": conf,
            "bootstrap": {"unit": "note", "n": 2000, "seed": 0}}


def _mock_cmp(a: tuple, b: tuple, d: dict, primary: bool) -> dict:
    out = {"n_notes": 60, "n_statements": 3000, "n_critical": 100,
           "a": {"recall": a[2], "precision": a[3], "f1": 0.4, "f2": a[1]},
           "b": {"recall": b[2], "precision": b[3], "f1": 0.4, "f2": b[1]}, "delta": {}}
    for m, (v, lo, hi) in d.items():
        out["delta"][m] = {"value": v, "ci95": [lo + 0.01, hi - 0.01], "p_a_not_better": 0.5}
        if primary:
            out["delta"][m]["ci_primary"] = [lo, hi]
    return out


def _decision_text(dec: str, a: str, b: str) -> str:
    return {"a_better": f"{a} better: the 98.33% interval of the F2 difference lies above 0",
            "b_better": f"{b} better: the 98.33% interval of the F2 difference lies below 0"}.get(
        dec, "no significant difference detected: the 98.33% interval of the F2 difference includes 0 (not evidence of "
             "equivalence)")


def _mock_final() -> dict:
    spec = {**_MOCK_SYSTEMS, **{k: _MOCK_SYSTEMS[v] for k, v in _MOCK_ALIAS.items()}}
    systems = {}
    for name, (kind, f2, r, p, auc, dirs) in spec.items():
        op = "answers" if kind == "pred_only" else "real_dev_threshold"
        test = _mock_metrics(f2, r, p, auc and round(auc - 0.05, 2))
        dev = _mock_metrics(round(f2 + 0.1, 2), r, p, auc, n_notes=20, n_stmt=1200, n_crit=40)
        ops_t = {op: test, **({"synthetic_dev_threshold": _mock_metrics(round(f2 - 0.1, 2), round(r - 0.2, 2), p,
                                                                         auc and round(auc - 0.05, 2))}
                             if kind != "pred_only" else {})}
        label = DISPLAY.get(name, (name,))[0] + (" (MOCK)" if name not in _MOCK_ALIAS else "")
        if name in ("bert_best", "lora_best"):
            label = f"{DISPLAY[name][0]} (= {_MOCK_ALIAS[name]})"
        systems[name] = {
            "label": label, "kind": kind, "prediction_dirs": [f"results/predictions/{d}" for d in dirs], "available": True,
            "reason": None, "excluded_dev_notes": ["mts-0001", "mts-0002"] if name == "llama_realdev_shot" else [],
            "excluded_dev_notes_source": "config.json excluded_note_ids" if name == "llama_realdev_shot" else None,
            "thresholds": None if kind == "pred_only" else {"real_dev": 0.5, "real_dev_by_fold": None, "real_test_applied": 0.5,
                                                            "synthetic_dev": 0.9, "synthetic_dev_config": None,
                                                            "synthetic_dev_note": None},
            "checks": [], "metrics": {"real_dev": {"in_sample_threshold": kind != "pred_only", "n_notes": 20, "n_statements": 1200,
                                                   "n_critical": 40, "pr_auc": auc, "operating_points": {op: dev}},
                                      "real_test": {"in_sample_threshold": False, "n_notes": 60, "n_statements": 3000,
                                                    "n_critical": 100, "pr_auc": test["pr_auc"], "operating_points": ops_t}}}
        if name in _MOCK_UNAVAILABLE:
            systems[name].update({"available": False, "reason": _MOCK_UNAVAILABLE[name], "thresholds": None, "metrics": {}})

    def prim(pid, a, b, d, dec, q):
        A, B = spec[a], spec[b]
        rec = {"id": pid, "question": q, "a": a, "b": b, "a_label": systems[a]["label"], "b_label": systems[b]["label"],
               "split": "real_test", "in_sample": False, "metric": "f2", "level": 1 - 0.05 / 3,
               "operating_point": "real_dev_threshold", "available": True, "reason": None,
               "result": _mock_cmp(A, B, d, True), "decision": dec, "decision_text": _decision_text(dec, a, b)}
        return rec

    P = [prim("P1", "lora", "lora_twin", {"f2": (0.10, 0.02, 0.18), "recall": (0.10, -0.02, 0.22),
                                          "precision": (0.10, 0.05, 0.15), "f1": (0.10, 0.02, 0.18)}, "a_better",
              "LoRA seed ensemble vs the same Qwen zero-shot (both thresholds on real_dev)"),
         prim("P2", "bert", "llama", {"f2": (-0.10, -0.20, -0.01), "recall": (0.0, -0.12, 0.12),
                                      "precision": (-0.30, -0.40, -0.20), "f1": (-0.20, -0.30, -0.10)}, "b_better",
              "BERT seed ensemble vs Llama-3.3-70B zero-shot"),
         prim("P3", "lora_lookalikes_with", "lora_lookalikes_without", {"f2": (0.10, -0.05, 0.25), "recall": (0.0, -0.1, 0.1),
                                                                         "precision": (0.10, -0.02, 0.22),
                                                                         "f1": (0.10, -0.05, 0.25)},
              "no_significant_difference", "Look-alikes: with vs without look-alikes in training (seed ensembles)")]
    for p in P:
        p["reported_next_to_it"] = {"synthetic_dev_threshold": _mock_cmp(spec[p["a"]], spec[p["b"]],
                                                                         {"f2": (-0.05, -0.15, 0.05)}, False)
                                    if p["id"] != "P2" else None,
                                    "pr_auc": {"n_notes": 60, "n_statements": 3000, "a_pr_auc": 0.5, "b_pr_auc": 0.4,
                                               "delta_pr_auc": {"value": 0.1, "ci95": [0.0, 0.2]}} if p["id"] != "P2" else None}
    sec_pairs = [("lora_best", "lora", "lora_best vs its v1 version"), ("lora_best", "llama", "lora_best vs llama"),
                 ("bert_best", "bert", "bert_best vs its v1 version"), ("bert_best", "llama", "bert_best vs llama"),
                 ("bert", "gptoss", None), ("lora", "gptoss", None), ("lora", "llama", None),
                 ("llama_realdev_shot", "llama", None), ("bert", "llama_realdev_shot", None),
                 ("lora", "llama_realdev_shot", None), ("bert_S", "bert", None), ("lora_S", "lora", None),
                 ("bert_S", "llama", None), ("lora_S", "llama", None), ("bert_R1", "bert_R2", None),
                 ("bert_R1", "bert_R0", None), ("lora_R1", "lora_R2", None), ("lora_R1", "lora_R0", None),
                 ("bert_D", "bert", None), ("bert_D", "llama", None), ("bert_D", "bert_S", None), ("lora_D", "lora", None),
                 ("lora_D", "llama", None)]
    sec = []
    for a, b, q in sec_pairs:
        gone = next((n for n in (a, b) if n in _MOCK_UNAVAILABLE), None)
        if gone:
            sec.append({"a": a, "b": b, "a_label": systems[a]["label"], "b_label": systems[b]["label"], "question": q,
                        "split": "real_test", "in_sample": False, "level": 0.95, "available": False,
                        "reason": f"{gone}: {_MOCK_UNAVAILABLE[gone]}", "result": None, "direction": None, "pr_auc": None})
            continue
        A, B = spec[a], spec[b]
        dv = round(A[1] - B[1], 2)
        lo, hi = round(dv - 0.1, 2), round(dv + 0.1, 2)
        sec.append({"a": a, "b": b, "a_label": systems[a]["label"], "b_label": systems[b]["label"], "question": q,
                    "split": "real_test", "in_sample": False, "level": 0.95, "available": True, "reason": None,
                    "result": _mock_cmp(A, B, {"f2": (dv, lo, hi), "recall": (round(A[2] - B[2], 2), -0.1, 0.1),
                                               "precision": (round(A[3] - B[3], 2), -0.1, 0.1),
                                               "f1": (dv, lo, hi)}, False),
                    "direction": "a_better" if lo + 0.01 > 0 else ("b_better" if hi - 0.01 < 0 else "no_significant_difference"),
                    "pr_auc": None})

    def no_next(ps, shift=0.0, recall=False):
        out = []
        for p in ps:
            q = json.loads(json.dumps({k: v for k, v in p.items() if k != "reported_next_to_it"}))
            for m in q["result"]["delta"].values():
                m["value"] = round(m["value"] + shift, 2)
                m["ci_primary"] = [round(m["ci_primary"][0] + shift, 2), round(m["ci_primary"][1] + shift, 2)]
            if recall:
                q["metric"] = "recall"
            out.append(q)
        return out

    sens = {"label_sets": {name: {"available": True, "reason": None, "dev_labels": dev, "eval_labels": test,
                                  "thresholds": {}, "thresholds_rechosen": no_next(P, sh), "thresholds_fixed": no_next(P, sh)}
                           for name, dev, test, sh in (("silver", "silver", "silver", -0.05),
                                                       ("panel_r0maj", "panel_dev_r0maj", "panel_r0maj", 0.0))},
            "unanimous_r0": {"available": True, "reason": None, "n_statements": 2500, "n_critical": 70, "n_notes": 60,
                             "primaries": no_next(P, 0.05)},
            "d25_subsets": {"available": True, "reason": None, "subsets": {
                k: {"definition": f"MOCK subset {k}", "metric": "recall" if "critical" in k or "positives" in k else "f2",
                    "n_statements": 2900, "n_critical": 90, "n_notes": 60,
                    "primaries": no_next(P, 0.0, "critical" in k or "positives" in k)}
                for k in ("without_a1_decided", "both_annotators_critical", "adjudication_decided_positives",
                          "screened_yes_notes", "without_uncertain")}}}
    agree = {sp: {"n": n, "binary_agreement": 0.97, "kappa_binary": 0.8, "six_way_agreement": 0.9, "kappa_six_way": 0.8,
                  "n_critical_reference": c, "n_critical_silver": c + 10, "confusion": {}}
             for sp, n, c in (("real_dev", 1200, 40), ("real_test", 3000, 100))}
    lab = lambda s, sp, n, nn, c: {"set": s, "path": f"data/real/labels/real80_{s}.jsonl", "sha256": "0" * 64,  # noqa: E731
                                   "n_rows_in_file": n, "splits": {sp: {"n_statements": n, "n_notes": nn, "n_critical": c}},
                                   "warnings": []}
    return {"schema_version": 1, "what": "ConsultTrace final analysis (MOCK)", "mode": "final",
            "created": "2027-01-10T12:00:00+02:00", "registered": "MOCK", "evaluation_split": "real_test", "in_sample": False,
            "notes": [_MOCK_NOTE],
            "settings": {"metric": "f2", "beta": 2, "n_boot": 2000, "seed": 0, "bootstrap_unit": "note", "family_alpha": 0.05,
                         "n_primary": 3, "primary_level": 1 - 0.05 / 3, "secondary_level": 0.95,
                         "threshold_rule": "max F2 on the system's real_dev statements",
                         "ensemble_rule": "per-statement mean of the members' scores", "crossfit_rule": "MOCK"},
            "inputs": {"config": {"path": "configs/final_analysis.yaml", "sha256": "0" * 64}, "git_head": "mock",
                       "labels": {"dev": lab("panel_dev", "real_dev", 1200, 20, 40), "test": lab("panel", "real_test", 3000, 60, 100)},
                       "prediction_files": {}, "synthetic_files": {}, "fold_files": {},
                       "freeze_manifest": {"path": "results/final_freeze_manifest.json", "sha256": "0" * 64,
                                           "created_at": "2027-01-09T12:00:00+02:00", "n_folders_checked": 50},
                       "test_lock": "allowed (MOCK)"},
            "systems": systems,
            "primary_3_model_choice": {"rule": "MOCK", "labels": "panel_dev", "chosen": "lora", "tie_break": "lora", "tied": False,
                                       "record": None, "candidates": {
                                           "lora": {"with": "lora_lookalikes_with", "without": "lora_lookalikes_without",
                                                    "pr_auc_real_dev": 0.5, "cross_fitted": False, "without_available": True,
                                                    "reason": None},
                                           "bert": {"with": "bert_lookalikes_with", "without": "bert_lookalikes_without",
                                                    "pr_auc_real_dev": 0.4, "cross_fitted": False, "without_available": True,
                                                    "reason": None}}},
            "variant_choice": {
                "lora_best": {"rule": "MOCK", "labels": "panel_dev", "chosen": "lora_T1", "record": None,
                              "candidates": {c: {"pr_auc_real_dev": _MOCK_SYSTEMS[c][4], "reason": None}
                                             for c in ("lora", "lora_T1", "lora_T2")}},
                "bert_best": {"rule": "MOCK", "labels": "panel_dev", "chosen": "bert_T2", "record": None,
                              "candidates": {c: {"pr_auc_real_dev": _MOCK_SYSTEMS[c][4], "reason": None}
                                             for c in ("bert", "bert_T1", "bert_T2")}}},
            "primary": P, "secondary": sec, "sensitivity": sens, "label_agreement": agree,
            "dev_label_consistency": {"dev_labels": "panel_dev", "test_labels": "panel", "n": 1200, "n_differ": 0,
                                      "examples": []},
            "warnings": []}


def _mock_cmp_panel(recall, precision, n=1000, crit=100) -> dict:
    tp = round(recall * crit)
    return {"n": n, "accuracy_6way": 0.9, "kappa_6way": 0.8, "accuracy_binary": 0.97, "kappa_binary": 0.85,
            "critical": {"reference_critical": crit, "panel_critical": round(tp / precision), "tp": tp,
                         "fp": round(tp / precision) - tp, "fn": crit - tp, "precision": precision, "recall": recall,
                         "f1": round(2 * precision * recall / (precision + recall), 4), "f2": 0.85},
            "subtype_agreement_both_critical": {"n": tp, "same": round(0.8 * tp), "rate": 0.8},
            "confusion": {"rows": "reference", "cols": "panel", "labels": list(TYPES), "matrix": [[0] * 6 for _ in TYPES]}}


def _mock_panel(phase: str, n: int) -> dict:
    src = {"panel:unanimous_r0": round(0.6 * n), "panel:consensus_r1": round(0.25 * n), "panel:consensus_r2": round(0.08 * n),
           "panel:consensus_r3": round(0.04 * n), "panel:majority": round(0.02 * n), "panel:majority_tiebreak": round(0.01 * n)}
    ref_name = "dataset" if phase == "syn" else "silver"
    return {"what": f"MOCK panel statistics, phase {phase}", "protocol": "panel_v1", "phase": phase, "created_at": "MOCK",
            "inputs": {}, "n_statements": n, "n_notes": {"syn": 30, "dev": 20, "test": 60}[phase],
            "round0": {"n": n, "fleiss_kappa_6way": 0.7, "fleiss_kappa_binary": 0.8,
                       "unanimous_6way": {"n": round(0.6 * n), "rate": 0.6},
                       "unanimous_binary": {"n": round(0.9 * n), "rate": 0.9}, "binary_disputes": round(0.1 * n),
                       "label_counts": {j: {t: n // 6 for t in TYPES} for j in JUDGES},
                       "confidence_counts": {j: {"high": n // 2, "medium": n // 3, "low": n - n // 2 - n // 3} for j in JUDGES}},
            "pairwise_round0": {"pairs": [], "mean_kappa_6way": 0.7, "mean_kappa_binary": 0.8},
            "judges_vs_final": {j: {"agreement_6way": 0.9, "kappa_6way": 0.8, "agreement_binary": 0.95, "kappa_binary": 0.85}
                                for j in JUDGES},
            "resolution": {"by_source": src, "resolved_by_consensus_per_round": {"0": src["panel:unanimous_r0"],
                                                                                 "1": src["panel:consensus_r1"],
                                                                                 "2": src["panel:consensus_r2"],
                                                                                 "3": src["panel:consensus_r3"]},
                           "fallback": {"majority": src["panel:majority"], "majority_tiebreak": src["panel:majority_tiebreak"],
                                        "tiebreak_precedence_used": 1},
                           "rounds_run": 3, "disputed_after_round0": n - src["panel:unanimous_r0"]},
            "deliberation": {"per_judge": {j: {"deliberation_answers": 400, "label_changes": 40, "subtype_only_changes": 5,
                                               "changes_to_final_label": 30, "transitions": {"INPATIENT_PLAN -> CRITICAL": 20}}
                                           for j in JUDGES},
                             "per_round": {"1": {"statements": 400, "answers": 2000, "label_changes": 150},
                                           "2": {"statements": 150, "answers": 750, "label_changes": 50},
                                           "3": {"statements": 70, "answers": 350, "label_changes": 20}},
                             "changed_by_deliberation": round(0.05 * n), "minority_view_won": round(0.04 * n),
                             "label_absent_in_round0": 0, "binary_changed": round(0.02 * n), "statements": []},
            "reference": {"name": ref_name, "note": "MOCK", "final": _mock_cmp_panel(0.9, 0.8, n),
                          "r0_majority": _mock_cmp_panel(0.9, 0.7, n),
                          "judges_round0": {j: _mock_cmp_panel(r, pr, n) for j, r, pr in
                                            zip(JUDGES, (0.9, 0.8, 0.9, 0.8, 0.9), (0.7, 0.8, 0.6, 0.7, 0.8))},
                          "final_on_unanimous_r0": _mock_cmp_panel(1.0, 0.9, round(0.6 * n)),
                          "final_on_deliberated": _mock_cmp_panel(0.8, 0.6, n - round(0.6 * n)),
                          "r0_majority_on_deliberated": _mock_cmp_panel(0.7, 0.5, n - round(0.6 * n))}}


def _mock_latency() -> dict:
    def sysrec(name, kind, s_note, peak, disk, load):
        return {"system": name, "kind": kind, "description": "MOCK", "load_seconds": load, "setup_seconds": 0.0 if kind != "llm" else 10.0,
                "warmup_notes": ["mts-0001"], "warmup_seconds": s_note,
                "timed": {"n_notes": 19, "n_statements": 1140, "wall_seconds": 19 * s_note, "seconds_per_note": s_note,
                          "statements_per_second": 60 / s_note, "per_note_seconds": {"min": s_note / 2, "median": s_note,
                                                                                     "max": s_note * 2}},
                "per_note": [], "memory": {"peak_bytes": peak * 2 ** 30, "peak_source": "MOCK"},
                "device": "mps (MLX)" if kind != "bert" else "mps", "precision": "MOCK",
                "disk": {"weights_bytes": disk * 2 ** 30, "parts": []}, "load_average": {"start": [1, 1, 1], "end": [1, 1, 1]}}
    return {"what": "MOCK latency", "created_at": "2027-01-08T12:00:00+02:00", "cost": "local hardware, $0 API",
            "runs_locally": True, "hardware": {"string": "MOCK machine, 40-core GPU, 128 GiB unified memory"},
            "software": {}, "notes": {"split": "real_dev", "n_notes": 20, "n_statements": 1200, "warmup": 1},
            "protocol": "MOCK",
            "systems": [sysrec("bioclinicalbert_ens", "bert", 1.0, 2, 1, 5), sysrec("qwen2.5-1.5b_lora_ens", "lora", 10.0, 20, 3, 10),
                        sysrec("qwen2.5-1.5b_yesno_zero", "lora", 3.0, 8, 3, 5), sysrec("llm_llama70b_zero", "llm", 30.0, 40, 40, 60),
                        sysrec("llm_gptoss120b_zero", "llm", 20.0, 70, 60, 90),
                        sysrec("llm_llama70b_realdevshot", "llm", 40.0, 50, 40, 60)]}


def _mock_showcase() -> dict:
    v = lambda *labs: dict(zip(JUDGES, labs))  # noqa: E731
    return {"schema_version": 1, "phase": "dev", "note_id": "mock-0001", "statement_id": "mock-0001#42",
            "section": "RECOMMENDATIONS", "excerpt": "MOCK: we will start drug X 5 mg daily and recheck labs in two weeks.",
            "rounds": [
                {"round": 0, "votes": v("CRITICAL/MED_START", "CRITICAL/MED_START", "INPATIENT_PLAN", "CRITICAL/MED_START",
                                        "INPATIENT_PLAN"),
                 "arguments": v("MOCK: continues after discharge.", "MOCK: I must act on it.", "MOCK: ward order today.",
                                "MOCK: new drug on the list.", "MOCK: no discharge timing.")},
                {"round": 1, "votes": v("CRITICAL/MED_START", "CRITICAL/MED_START", "CRITICAL/MED_START", "CRITICAL/MED_START",
                                        "INPATIENT_PLAN"),
                 "arguments": v("MOCK: rule A1 applies.", "MOCK: keep.", "MOCK: A1 convinces me; the drug continues.",
                                "MOCK: keep.", "MOCK: still no timing word.")},
                {"round": 2, "votes": v(*["CRITICAL/MED_START"] * 5),
                 "arguments": v("MOCK: keep.", "MOCK: keep.", "MOCK: keep.", "MOCK: keep.", "MOCK: A1 decides it; I change.")}],
            "outcome": {"label": "CRITICAL", "subtype": "MED_START", "source": "panel:consensus_r2", "rounds": 2},
            "why_interesting": "MOCK: a minority view convinced the panel by citing a guideline rule."}


def _mock_examples() -> tuple[dict, dict]:
    """Fake concrete examples (syn_example.json, dev_cases.json) in the schema of consulttrace.report.final_examples."""
    systems = {"bert_best": {"system": "bert_T2", "members": [f"bert_T2hn_v1_s{s}@realdev" for s in (13, 14, 15)],
                             "threshold_real_dev": 0.5, "threshold_synthetic_dev": 0.9},
               "lora_best": {"system": "lora_T1", "members": [f"lora_T1ep2_v1_s{s}@realdev" for s in (13, 14, 15)],
                             "threshold_real_dev": 0.5, "threshold_synthetic_dev": 0.9}}

    def dec(truth, b, lo, rank=None):
        out = {}
        for role, v in (("bert_best", b), ("lora_best", lo)):
            out[role] = {"score": v, "flagged": v >= 0.5, "correct": (v >= 0.5) == bool(truth)}
            if rank:
                out[role]["rank"] = rank
        return out

    stmts = [("mock-syn-0001#5", "c1", "CRITICAL", "MED_START", None, True, "MOCK: start drug X 5 mg daily.", 0.9, 0.9),
             ("mock-syn-0001#7", "d1", "HISTORY", None, True, True, "MOCK: drug X 5 mg daily for years.", 0.1, 0.1),
             ("mock-syn-0001#9", "d2", "INPATIENT_PLAN", None, False, True, "MOCK: repeat the lab test tonight.", 0.7, 0.8),
             ("mock-syn-0001#3", "d3", "DONE_INPATIENT", None, False, False, "MOCK: drug Y given on admission.", 0.2, 0.1)]
    syn = {"schema_version": 1, "what": _MOCK_NOTE, "generated_by": "MOCK",
           "note": {"note_id": "mock-syn-0001", "split": "dev", "specialty": "mockology", "archetype_title": "MOCK archetype",
                    "generator": "MOCK", "n_statements": 20},
           "systems": systems,
           "statements": [{"statement_id": sid, "item_id": it, "section": "ASSESSMENT AND PLAN", "text": t, "label": lab,
                           "subtype": sub, "matched_entity": me, "scenario_content": "MOCK scenario item", "phrasing": "MOCK",
                           "main": main, "decisions": dec(lab == "CRITICAL", b, lo)}
                          for sid, it, lab, sub, me, main, t, b, lo in stmts],
           "note_summary": {r: {"n_statements": 20, "n_critical": 1, "tp": 1, "fp": 1, "fn": 0,
                                "false_alarms": [{"statement_id": "mock-syn-0001#9", "label": "INPATIENT_PLAN", "item_id": "d2"}]}
                            for r in systems},
           "sources": {}}
    cases = [("mock-0001#5", "mock-0001", "PLAN", "false_alarm", True, "INPATIENT_PLAN", None, 0.9, 0.8, 3),
             ("mock-0002#9", "mock-0002", "HISTORY OF PRESENT ILLNESS", "miss", True, "CRITICAL", "FOLLOW_UP_TEST", 0.2, 0.1, 400),
             ("mock-0003#2", "mock-0003", "IMPRESSION", "false_alarm", False, "OTHER", None, 0.7, 0.6, 20)]
    dev = {"schema_version": 1, "what": _MOCK_NOTE, "generated_by": "MOCK", "phase": "real_dev",
           "credit": "MOCK credit line", "verbatim_check": "MOCK", "labels": {"set": "panel_dev"}, "systems": systems,
           "dev_totals": {r: {"n_statements": 1200, "n_critical": 40, "tp": 30, "fp": 50, "fn": 10,
                              "fp_by_type": {"INPATIENT_PLAN": 35, "OTHER": 10, "HISTORY": 5}} for r in systems},
           "cases": [{"statement_id": sid, "note_id": nid, "section": sec, "phase": "real_dev", "error": err, "main": main,
                      "panel_label": lab, "panel_subtype": sub, "panel_source": "panel:unanimous_r0",
                      "decisions": dec(lab == "CRITICAL", b, lo, rank), "paraphrase": f"MOCK paraphrase of {sid}.",
                      "cause": "MOCK likely cause.", "cause_full": "MOCK likely cause, in full."}
                     for sid, nid, sec, err, main, lab, sub, b, lo, rank in cases]}
    dev["cases"][1]["contrast"] = {"statement_id": "mock-0002#20", "section": "PLAN", "panel_label": "CRITICAL",
                                   "panel_subtype": "FOLLOW_UP_TEST", "decisions": dec(True, 0.4, 0.6, 50)}
    dev["cases"][1]["training_evidence"] = {"what": "MOCK", "n": 400, "in_plan_sections": 380, "share_in_plan_sections": 0.95,
                                            "word": "pending", "with_word": 2}
    return syn, dev


_MOCK_V2_CRIT = [("C1", "explicit post-discharge cue rate on CRITICAL <= 15%", 0.15),
                 ("C2", "in-hospital cue rate on INPATIENT_PLAN <= 20%", 0.2),
                 ("C3", "planted INPATIENT_PLAN per CRITICAL >= 1.2", 1.2),
                 ("C4", "median note length >= 450 words", 450),
                 ("C5", "plan-section C2ST AUC lower for v2 than for v1 by >= 0.02", 0.02),
                 ("C6", "cross-family audit disagreement on planted CRITICAL <= 7.7%", 0.077)]
# (v1, pilot-1 v2, pilot-2 v2) per criterion; C5: (v1 AUC, v2 AUC) per pilot. Pilot 2 fails C5 only -> rejected, as the
# registered decision schema of gen.v2_acceptance (decision + pilot_history) records it.
_MOCK_V2_VALUES = {"C1": (0.25, 0.10, 0.10), "C2": (0.35, 0.10, 0.05), "C3": (0.30, 1.50, 1.50), "C4": (350.0, 500.0, 600.0),
                   "C5": ((0.95, 0.96), (0.95, 0.94)), "C6": (0.07, 0.03, 0.03)}
_MOCK_V2_PILOT_DIRS = ("data/synthetic/v2_pilot1", "data/synthetic/v2")


def _mock_v2_criteria(pilot: int) -> dict:
    out = {}
    for cid, _, th in _MOCK_V2_CRIT:
        v = _MOCK_V2_VALUES[cid]
        if cid == "C5":
            v1, v2 = v[pilot - 1]
            out[cid] = {"v1": v1, "v2": v2, "pass": round(v1 - v2, 4) >= th}
        else:
            v1, v2 = v[0], v[pilot]
            out[cid] = {"v1": v1, "v2": v2, "pass": v2 >= th if cid in ("C3", "C4") else v2 <= th}
    return out


def _mock_acceptance(pilot: int | None = None) -> dict:
    """The final acceptance.json (pilot=None: decision + pilot_history) or one pilot's acceptance_pilot.json."""
    last = 2 if pilot is None else pilot
    cr = _mock_v2_criteria(last)
    crit = [{"id": c, "criterion": t, "threshold": th, "v1": cr[c]["v1"], "v2": cr[c]["v2"],
             "v1_minus_v2": round(cr[c]["v1"] - cr[c]["v2"], 4) if c == "C5" else None, "pass": cr[c]["pass"],
             "v1_would_pass": None} for c, t, th in _MOCK_V2_CRIT]
    failed = [c["id"] for c in crit if not c["pass"]]
    out = {"generated_at": "MOCK", "label": "pilot", "splits": ["dev", "train"], "registered": "MOCK",
           "thresholds": {c: th for c, _, th in _MOCK_V2_CRIT}, "criteria": crit,
           "overall": "FAIL" if failed else "PASS",
           "v2_status": {"planned": 1500, "generated": 100, "complete": False, "stale_final": False, "passing_not_in_final": 0},
           "values": {"v1": {"n_notes": 1300}, "v2": {"n_notes": 95},
                      "real": {"real_dev_silver_labels": {"post_discharge_cue_on_critical": {"rate": 0.1, "k": 4, "n": 40},
                                                          "inpatient_cue_on_inpatient_plan": {"rate": 0.1, "k": 8, "n": 80},
                                                          "inpatient_plan_per_critical_all": {"value": 2.0}},
                               "length_real_dev_plus_pool": {"median": 500.0}}}}
    if pilot is None:
        out["v2_status"] = f"rejected on its pilot 2 (criteria failed: {', '.join(failed)})"
        out["decision"] = {"result": "REJECTED", "failed": failed, "met": len(crit) - len(failed), "of": len(crit),
                           "decided_on": f"{_MOCK_V2_PILOT_DIRS[1]}/acceptance_pilot.json",
                           "rule": "MOCK: if the second pilot fails any criterion, v2 is rejected on its pilot",
                           "notes": "MOCK: pilot 2 moved C5 the right way but not far enough.",
                           "consequence": "MOCK: generation stopped; v1 enters the systems freeze"}
        out["pilot_history"] = [{"pilot": k, "file": f"{_MOCK_V2_PILOT_DIRS[k - 1]}/acceptance_pilot.json", "label": "pilot",
                                 "generated_at": "MOCK", "criteria": _mock_v2_criteria(k)} for k in (1, 2)]
    return out


def _mock_stage2() -> dict:
    def m(r, p, fa):
        return {"recall": r, "precision": p, "f2": round(5 * p * r / (4 * p + r), 4), "fa_per_letter": fa, "n_letters": 200,
                "n_omitted": 100, "n_notes": 120,
                "ci95": {"recall": _band(r, 0.05), "precision": _band(p, 0.05), "fa_per_letter": [max(0, fa - 0.05), fa + 0.05]}}
    sets = lambda r: {"oracle": {"test": m(r, 0.9, 0.1)}, "e2e:bioclinicalbert": {"test": m(r, 0.6, 0.3)},  # noqa: E731
                      "e2e:qwen2.5-1.5b_lora": {"test": m(r - 0.1, 0.7, 0.2)}}
    return {"meta": {"stage": "MOCK"}, "dataset": {"kept": {"letters": 300, "omitted_pairs": 200, "pairs": 1000}},
            "detector_a": {"metrics": {"lexical": sets(0.9), "embedding": sets(0.8)}},
            "detector_b": {"metrics": sets(0.9), "full": {"complete": True}, "model_key": "MOCK-LLM"}}


def write_mock(root, marker: bool = True) -> Path:
    """Write the fake input tree under `root` and return it. With `marker`, MOCK_DATA.json makes every slide and figure
    built from it carry a MOCK mark (the deck's --final refuses such a root)."""
    root = Path(root)
    root.mkdir(parents=True, exist_ok=True)
    if marker:
        _w(root, MOCK_MARKER, {"what": _MOCK_NOTE})
    elif (root / MOCK_MARKER).exists():
        (root / MOCK_MARKER).unlink()
    _w(root, REL["final"], _mock_final())
    _w(root, REL["latency"], _mock_latency())
    _w(root, REL["showcase"], _mock_showcase())
    ex_syn, ex_dev = _mock_examples()
    _w(root, REL["ex_syn"], ex_syn)
    _w(root, REL["ex_dev"], ex_dev)
    for ph, n in (("syn", 1000), ("dev", 1200), ("test", 3000)):
        _w(root, REL[f"panel_{ph}"], _mock_panel(ph, n))
    _w(root, REL["v2"], _mock_acceptance())
    for k, d in enumerate(_MOCK_V2_PILOT_DIRS, 1):
        _w(root, f"{d}/acceptance_pilot.json", _mock_acceptance(k))
        _w(root, f"{d}/plan_summary.json", {"v2": {"prompt_version": f"mock_v{k}"}, "what": _MOCK_NOTE})
    _w(root, REL["pool"], {"what": _MOCK_NOTE, "counts": {"corpus_notes": 2000, "start": 300, "after_scope_filters": 100,
                                                         "near_duplicates_dropped": 0, "kept_notes": 100, "statements": 5000},
                           "spec": {"near_duplicate": {"measure": "word 5-gram Jaccard", "drop_if_at_least": 0.5}},
                           "annotated_id_check": {"max_jaccard_kept_to_annotated": 0.1}})
    _w(root, REL["teacher"], {"what": _MOCK_NOTE, "teacher": {"model": "llama-3.3-70b", "mode": "zero"},
                              "pool": {"notes": 100, "statements": 5000}, "notes": 100, "statements": 5000, "positives": 500,
                              "positive_rate": 0.1, "notes_dropped": [], "statements_dropped": 0})
    _w(root, REL["qa_exemplars"], {"what": _MOCK_NOTE, "added_check": {"max_jaccard_source_note_vs_real_test_note": 0.1,
                                                                       "threshold_for_near_duplicate": 0.5}})
    dry = _mock_final()
    dry.update({"mode": "dev_dry_run", "evaluation_split": "real_dev", "in_sample": True})
    _w(root, REL["dry"], dry)
    _w(root, REL["stage2"], _mock_stage2())
    _w(root, REL["eda"], {"realism": {"length": {"synthetic": {"median": 400.0}, "real_dev": {"median": 600.0},
                                                 "real (80 annotated)": {"median": 550.0}}}})
    _w(root, REL["dataset"], {"real_silver": {"real_dev": {"notes": 20, "statements": 1200, "critical": 40},
                                              "real_test": {"notes": 60, "statements": 3000, "critical": 100}},
                              "synthetic": {"train": {"notes": 1000, "statements": 30000, "critical": 3000},
                                            "dev": {"notes": 200, "statements": 6000, "critical": 600},
                                            "test_id": {"notes": 200, "statements": 6000, "critical": 600},
                                            "test_ood_generator": {"notes": 100, "statements": 4000, "critical": 400},
                                            "test_ood_specialty": {"notes": 100, "statements": 4000, "critical": 400}}})
    _w(root, REL["mtsamples"], {"csv_rows": 5000, "unique_transcriptions": 2000, "consult_like": 300, "candidates": 200})
    _w(root, REL["errors"], {"policy": "MOCK", "categories": [
        {"name": "In-hospital plan flagged", "kind": "FP", "count": {"a": 100, "b": 50}, "cause": "MOCK cause",
         "fix": "MOCK fix"},
        {"name": "Diagnosis, finding or other text flagged", "kind": "FP", "count": {"a": 50}, "cause": "MOCK", "fix": "MOCK"},
        {"name": "Other critical advice missed", "kind": "FN", "count": {"a": 20}, "cause": "MOCK", "fix": "MOCK"}]})
    for name, f2 in (("bioclinicalbert", 0.9), ("qwen2.5-1.5b_lora", 0.9), ("qwen2.5-1.5b_yesno_zero", 0.6),
                     ("llm_llama70b_zero", 0.9)):
        sp = {f"{s}{suf}": {"f2": f2, "recall": 0.9, "precision": 0.9, "n_critical": 100, "n_notes": 60}
              for s in ("test_id", "test_ood_generator", "test_ood_specialty") for suf in ("", "@llm60")}
        _w(root, f"{METRICS_DIR}/{name}.json", {"model": name, "splits": sp})
    _w(root, f"{EXPLOG_DIR}/bioclinicalbert.json", {"config": {"epochs": 3, "lr": 2e-05, "batch_size": 32, "max_len": 160,
                                                               "seed": 13}, "n_train": 30000, "n_pos": 3000})
    _w(root, f"{EXPLOG_DIR}/qwen2.5-1.5b_lora.json", {"config": {"epochs": 1.0, "batch_size": 16, "lr": 0.0001, "num_layers": 16,
                                                                 "rank": 8, "scale": 20.0, "seed": 13},
                                                      "n_train_examples": 15000, "iters": 1000})
    for dt, dp, sec in (("bfloat16", 0.03, 1.0), ("float32", 0.00001, 4.0)):
        _w(root, f"{EXPLOG_DIR}/invariance_{dt}.json",
           {"what": "batch-invariance check of LoRA/Qwen scoring (protocol v2.1 §12)", "score_dtype": dt,
            "precision": {"MLX_ENABLE_TF32": "0" if dt == "float32" else "unset (MLX default 1 = TF32 on)"},
            "statements": {"split": "real_dev", "n": 200, "notes": 20},
            "batch_16_vs_1": {"max_abs_dp": dp, "mean_abs_dp": dp / 10, "p99_abs_dp": dp / 2, "n_identical": 0},
            "seconds_per_100_statements": {"batch_16": sec, "batch_1": 2 * sec}})
    _w(root, REL["silver_agreement"], {"n_statements_both": 4000, "kappa_6way": 0.9, "kappa_binary_critical": 0.9})
    (root / "logs" / "registration").mkdir(parents=True, exist_ok=True)
    (root / PREREG_LOG).write_text("2026-12-17 10:59:00 IST amendment 2 registered (MOCK line); state: no AI-panel label, "
                                   "no data-v2 note, no tuned model (MOCK)\n2026-12-18 10:00:00 IST amendment 3 registered "
                                   "(MOCK line)\n", encoding="utf-8")
    (root / REGISTRATION_DIR / "mock.sha256.ots").write_bytes(b"MOCK")
    (root / READ_LEDGER).write_text(json.dumps({"time_ist": "MOCK", "tool": "final_analysis", "label_set": "panel"}) + "\n",
                                    encoding="utf-8")
    return root


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--root", default=str(ROOT), help="folder the inputs are read from (default: the repository)")
    ap.add_argument("--out", default=None, help="output folder (default: visuals/result_figures, or <root>/figures for a "
                                                "mock root)")
    ap.add_argument("--write-mock", metavar="DIR", help="write a fake input tree to DIR and exit")
    a = ap.parse_args(argv)
    if a.write_mock:
        print(write_mock(a.write_mock))
        return
    inp = Inputs(a.root)
    out = Path(a.out) if a.out else (inp.root / "figures" if inp.mock else OUT)
    for k, p in make_all(inp, out).items():
        print(f"{k:18s} {p if p else 'skipped (inputs missing)'}")


if __name__ == "__main__":
    main()
