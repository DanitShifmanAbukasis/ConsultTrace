"""Shared visual style for every EDA figure and the HTML report.

The palette matches the proposal/midterm slides. Every figure and the HTML report import their colours from here;
no other module hard-codes a colour.
"""
from __future__ import annotations

import textwrap
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib import font_manager  # noqa: E402
from matplotlib.colors import LinearSegmentedColormap, to_hex, to_rgb  # noqa: E402

# ---- text / neutral colours ------------------------------------------------------------------------------------
NAVY = "#122538"          # primary text, "real" data
DARK = "#243648"          # secondary text
SLATE = "#64748B"         # muted text
GREY = "#7D8A94"          # muted text / unlabelled reference data
TEAL = "#138A90"          # small-caps / section accent, "synthetic" data
PANEL = "#F5F8FA"         # panel fill
PANEL_TEAL = "#EAF5F4"    # panel fill (accent)
BORDER = "#DEE7EB"        # borders, grid lines
BORDER_TEAL = "#CEE2E1"   # borders (accent)

# ---- label classes ---------------------------------------------------------------------------------------------
LABEL_COLORS = {
    "CRITICAL": "#26715E",        # green = "keep" (must reach the discharge letter)
    "HISTORY": "#B45B52",
    "RULED_OUT": "#DEA548",
    "DONE_INPATIENT": "#8C5A9E",
    "INPATIENT_PLAN": "#3B6FB6",
    "OTHER": "#B8C2CC",
}
LABEL_ORDER = ["CRITICAL", "INPATIENT_PLAN", "DONE_INPATIENT", "RULED_OUT", "HISTORY", "OTHER"]
DISTRACTOR_TYPES = ["INPATIENT_PLAN", "DONE_INPATIENT", "RULED_OUT", "HISTORY"]
CRITICAL_SUBTYPES = ["MED_START", "MED_CHANGE", "FOLLOW_UP_TEST", "FOLLOW_UP_VISIT", "MONITORING", "RESTRICTION"]

# ---- display names: ONE naming table for the deck, the results figures and the EDA figures --------
try:
    from consulttrace.report.deck_lib import LABEL_NAMES, SPLIT_NAMES, SPLIT_SHORT
except Exception:  # pragma: no cover - identical fallback when the deck code (python-pptx) is unavailable
    SPLIT_NAMES = {"train": "Synthetic train", "dev": "Synthetic dev", "test_id": "Synthetic test (unseen archetypes)",
                   "test_ood_generator": "Held-out writer (Qwen3.6)", "test_ood_specialty": "Held-out specialties",
                   "real_dev": "Real dev", "real_test": "Real test"}
    SPLIT_SHORT = {"train": "Syn. train", "dev": "Syn. dev", "test_id": "Syn. test", "test_ood_generator": "Held-out writer",
                   "test_ood_specialty": "Held-out specialties", "real_dev": "Real dev", "real_test": "Real test"}
    LABEL_NAMES = {"CRITICAL": "CRITICAL", "HISTORY": "HISTORY", "RULED_OUT": "RULED OUT", "DONE_INPATIENT": "DONE IN HOSPITAL",
                   "INPATIENT_PLAN": "IN-HOSPITAL PLAN", "OTHER": "OTHER"}
try:
    from consulttrace.report.deck_results import SYS_SHORT as SYSTEM_NAMES
except Exception:  # pragma: no cover
    SYSTEM_NAMES = {}
# compact tick labels derived from the deck names (confusion matrices); the full names are shown alongside
LABEL_ABBR = {"CRITICAL": "CRIT", "HISTORY": "HIST", "RULED_OUT": "R/O", "DONE_INPATIENT": "DONE", "INPATIENT_PLAN": "IHP",
              "OTHER": "OTH"}
LABEL_SHORT = LABEL_ABBR
# terms that must never appear in a slide figure (old label / split names)
FORBIDDEN_SLIDE_TERMS = ["INPATIENT_PLAN", "INPATIENT PLAN", "DONE INPATIENT", "DONE_INPATIENT", "OOD-gen", "OOD-spec", "RULED_OUT"]


def label_name(t: str) -> str:
    return LABEL_NAMES.get(t, str(t).replace("_", " "))


def split_name(s: str, short: bool = True) -> str:
    return (SPLIT_SHORT if short else SPLIT_NAMES).get(s, s)


def system_name(m: str) -> str:
    return SYSTEM_NAMES.get(m, m)


# ---- sources and generators: navy / teal / greys only — never a label hue ------------------------------------------
SOURCE_COLORS = {"real": NAVY, "synthetic": TEAL}
GENERATOR_COLORS = {
    "gemma-4-26b-a4b": TEAL,          # training generator 1
    "gpt-oss-120b": "#7FC6C9",        # training generator 2 (light teal)
    "qwen3.6-35b-a3b": GREY,          # held-out writer (test only)
}
GENERATOR_SHORT = {"gemma-4-26b-a4b": "Gemma-4", "gpt-oss-120b": "gpt-oss-120b", "qwen3.6-35b-a3b": "Qwen3.6",
                   "nemotron-3.5-30b-a3b": "Nemotron-3.5", "glm-4.7-flash": "GLM-4.7-Flash"}
REAL_POOL_COLOR = "#C7D0D6"   # unlabelled MTSamples consult notes outside the 80 annotated ones (light grey context)
SYSTEM_COLORS = [GREY, NAVY, TEAL, "#7FC6C9", "#2F4A6B", "#A9B4BE"]   # model series (matches the deck's SYS_PALETTE)


def _blend(c1: str, c2: str, t: float) -> str:
    a, b = to_rgb(c1), to_rgb(c2)
    return to_hex(tuple(x + (y - x) * t for x, y in zip(a, b)))


# CRITICAL subtypes: one green family, so "green = critical" holds in every chart
SUBTYPE_COLORS = {s: _blend("#173F35", "#CFE7DE", i / (len(CRITICAL_SUBTYPES) - 1)) for i, s in enumerate(CRITICAL_SUBTYPES)}
SEQ_CMAP = LinearSegmentedColormap.from_list("ct_seq", [PANEL, BORDER_TEAL, TEAL, NAVY])
SEQ_CMAP_CRIT = LinearSegmentedColormap.from_list("ct_seq_crit", [PANEL, "#CFE7DE", LABEL_COLORS["CRITICAL"], "#173F35"])
DIV_CMAP = LinearSegmentedColormap.from_list("ct_div", [LABEL_COLORS["HISTORY"], "#FFFFFF", TEAL])


def generator_color(g: str) -> str:
    return GENERATOR_COLORS.get(g, SLATE)


def group_color(g: str) -> str:
    """Colour of a comparison group (real data, a generator, the unlabelled real pool)."""
    if g in GENERATOR_COLORS:
        return GENERATOR_COLORS[g]
    if g.startswith("real"):
        return REAL_POOL_COLOR if "pool" in g else NAVY
    if g == "synthetic":
        return TEAL
    return SLATE


# ---- fonts and rcParams ----------------------------------------------------------------------------------------
# The deck uses Aptos; register the local font files so every figure matches it (fallback: DejaVu Sans).
_APTOS_FILES = ["Aptos.ttf", "Aptos-Bold.ttf", "Aptos-Italic.ttf", "Aptos-Bold-Italic.ttf"]


def _register_aptos() -> str:
    found = False
    for name in _APTOS_FILES:
        p = Path.home() / "Library" / "Fonts" / name
        if p.exists():
            font_manager.fontManager.addfont(str(p))
            found = True
    return "Aptos" if found else "DejaVu Sans"


FONT = _register_aptos()
HTML_FONT_STACK = "Aptos, 'Helvetica Neue', Helvetica, Arial, 'DejaVu Sans', sans-serif"
DPI = 170


def apply() -> None:
    plt.rcParams.update({
        "font.family": "sans-serif", "font.sans-serif": [FONT, "DejaVu Sans"],
        "font.size": 12, "axes.titlesize": 13, "axes.titleweight": "bold", "axes.titlecolor": NAVY,
        "axes.titlelocation": "left", "axes.titlepad": 8,
        "axes.labelsize": 12, "axes.labelcolor": DARK, "xtick.labelsize": 11, "ytick.labelsize": 11,
        "xtick.color": DARK, "ytick.color": DARK, "legend.fontsize": 11, "legend.title_fontsize": 11,
        "legend.frameon": False, "text.color": NAVY, "axes.edgecolor": GREY, "axes.linewidth": 0.9,
        "axes.spines.top": False, "axes.spines.right": False, "axes.grid": False, "grid.color": BORDER,
        "grid.linewidth": 0.8, "figure.facecolor": "white", "axes.facecolor": "white", "savefig.facecolor": "white",
        "figure.dpi": 100, "savefig.dpi": DPI, "axes.prop_cycle": matplotlib.cycler(color=[NAVY, TEAL, "#3B6FB6", "#DEA548", "#8C5A9E", "#B45B52", SLATE]),
        "patch.edgecolor": "white", "hatch.color": GREY,
    })


apply()


# ---- figure helpers --------------------------------------------------------------------------------------------
class FigureRegistry:
    """Collects every saved figure with its caption so the HTML report and README stay in sync."""

    def __init__(self, fig_dir: Path):
        self.fig_dir = Path(fig_dir)
        self.fig_dir.mkdir(parents=True, exist_ok=True)
        self.items: list[dict] = []

    def save(self, fig, name: str, title: str, caption: str, objective: str) -> dict:
        path = self.fig_dir / f"{name}.png"
        fig.savefig(path, dpi=DPI, facecolor="white")
        plt.close(fig)
        rec = {"name": name, "file": f"figures/{name}.png", "title": title, "caption": caption, "objective": objective}
        self.items = [r for r in self.items if r["name"] != name] + [rec]
        return rec


def titled(fig, title: str, subtitle: str | None = None, *, wrap: int | None = None) -> None:
    """Left-aligned finding title (bold) + muted subtitle, then lay out the axes underneath."""
    w, h = fig.get_size_inches()
    t_wrap = wrap or int(w * 8.2)
    s_wrap = int(t_wrap * 1.38)
    title = "\n".join(textwrap.wrap(title, t_wrap))
    n_t = title.count("\n") + 1
    sub = "\n".join(textwrap.wrap(subtitle, s_wrap)) if subtitle else ""
    n_s = (sub.count("\n") + 1) if sub else 0
    top_in = 0.14 + 0.29 * n_t + 0.23 * n_s + 0.06
    fig.text(0.012, 1 - 0.12 / h, title, ha="left", va="top", fontsize=15, fontweight="bold", color=NAVY)
    if sub:
        fig.text(0.012, 1 - (0.17 + 0.29 * n_t) / h, sub, ha="left", va="top", fontsize=11.5, color=SLATE)
    fig.tight_layout(rect=(0, 0, 1, 1 - top_in / h), pad=0.7)


def no_data(ax, msg: str = "no data yet") -> None:
    ax.text(0.5, 0.5, msg, ha="center", va="center", transform=ax.transAxes, color=GREY, fontsize=12, style="italic")
    ax.set_xticks([])
    ax.set_yticks([])
    for s in ax.spines.values():
        s.set_visible(False)


def bar_labels(ax, bars, labels, *, inside: bool = False, color: str = DARK, fontsize: float = 11, pad: float = 3,
               horizontal: bool = False) -> None:
    for b, lab in zip(bars, labels):
        if lab is None or lab == "":
            continue
        if horizontal:
            x = b.get_x() + b.get_width()
            y = b.get_y() + b.get_height() / 2
            ax.annotate(lab, (x, y), xytext=(-pad if inside else pad, 0), textcoords="offset points",
                        ha="right" if inside else "left", va="center", fontsize=fontsize,
                        color="white" if inside else color)
        else:
            x = b.get_x() + b.get_width() / 2
            y = b.get_y() + b.get_height()
            ax.annotate(lab, (x, y), xytext=(0, -pad if inside else pad), textcoords="offset points",
                        ha="center", va="top" if inside else "bottom", fontsize=fontsize,
                        color="white" if inside else color)


def text_color_for(bg_hex: str) -> str:
    r, g, b = to_rgb(bg_hex)
    return "white" if (0.299 * r + 0.587 * g + 0.114 * b) < 0.55 else NAVY


def heat_table(ax, data, row_labels, col_labels, *, annot=None, cmap=SEQ_CMAP, vmin=None, vmax=None,
               fontsize: float = 11, xrot: float = 0) -> None:
    """Annotated heatmap with readable cell text."""
    import numpy as np

    arr = np.asarray(data, dtype=float)
    shown = np.where(np.isnan(arr), np.nan, arr)
    vmin = np.nanmin(shown) if vmin is None and np.isfinite(shown).any() else (vmin or 0)
    vmax = np.nanmax(shown) if vmax is None and np.isfinite(shown).any() else (vmax or 1)
    if vmax == vmin:
        vmax = vmin + 1
    im = ax.imshow(np.nan_to_num(shown, nan=vmin), cmap=cmap, vmin=vmin, vmax=vmax, aspect="auto")
    ax.set_xticks(range(len(col_labels)), col_labels, rotation=xrot, ha="right" if xrot else "center")
    ax.set_yticks(range(len(row_labels)), row_labels)
    ax.tick_params(length=0)
    for s in ax.spines.values():
        s.set_visible(False)
    ax.set_xticks([x - 0.5 for x in range(1, len(col_labels))], minor=True)
    ax.set_yticks([y - 0.5 for y in range(1, len(row_labels))], minor=True)
    ax.grid(which="minor", color="white", linewidth=2)
    ax.tick_params(which="minor", length=0)
    if annot is not None:
        for i in range(arr.shape[0]):
            for j in range(arr.shape[1]):
                txt = annot[i][j]
                if txt is None or txt == "":
                    continue
                v = arr[i, j]
                frac = 0 if np.isnan(v) else (v - vmin) / (vmax - vmin)
                bg = to_hex(cmap(min(max(frac, 0), 1)))
                ax.text(j, i, txt, ha="center", va="center", fontsize=fontsize, color=text_color_for(bg))
    return im
