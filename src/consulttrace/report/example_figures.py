"""The concrete-example figures of the README (§6.11), drawn with matplotlib in the design of the final figures (colours,
type and label chips of final_figures and deck_lib); every number and every example text comes from the files below, none
is typed here. No slide footer, no page number; 12 in wide at 150 dpi (1,800 px), no text under 11 pt.

  visuals/example_synthetic_note.png          one drug, four labels: synthetic dev note syn-cardiology-00022, the scenario
                                              items the sampler fixed (data/synthetic/v1/scenarios.jsonl) and the sentences
                                              the LLM wrote, with their labels (data/processed/synthetic_statements.jsonl;
                                              word count: data/synthetic/v1/notes_final.jsonl); synthetic text, in full
  visuals/example_input_output.png            model input -> output of the FINAL systems (the registered final variants'
                                              seed ensembles): the main statements of the synthetic example
                                              (results/final/examples/syn_example.json) and the first main real_dev case
                                              (results/final/examples/dev_cases.json, the authors' paraphrase): the input as
                                              the models read it (consulttrace.models.lora_qwen.prompt) and each system's
                                              score against its real-dev threshold (checked against
                                              results/final/tables/thresholds.csv); a system without a threshold (a
                                              prompted LLM, should the example files carry one; they do not) is shown with
                                              its answer only
  visuals/example_real_note_before_after.png  preprocessing of real_dev note mts-3198: the flattened MTSamples CSV cell ->
                                              restored section headers and numbered statements (consulttrace.segment) with
                                              their AI-panel labels (data/real/labels/real80_panel_dev.jsonl)

Publication rule (D35/D36): a real note appears only as real_dev excerpts under six words or as the authors' paraphrase,
credited to MTSamples.com. The real_dev text (data/real/real80.jsonl, git-ignored) is read through the test firewall of
consulttrace.gen.prompts.load_real_dev_notes (a line is parsed only when its id is a real_dev id). Every real excerpt is
cut so that no run of more than five consecutive words of its note is shown, across neighbouring excerpts too, and checked
with final_examples.longest_shared_span; every figure is checked to name no real_test note (ids from the text-free
data/processed/real80_notes_meta.jsonl). Without the MTSamples text the real-note figure is skipped and its PNG kept.

These three files used to be screenshots of midterm slides (report.export_visuals, which no longer writes them).

Usage:
  PYTHONPATH=src .venv/bin/python -m consulttrace.report.example_figures                    # -> visuals/
  PYTHONPATH=src .venv/bin/python -m consulttrace.report.example_figures --out-dir build/example_figures --only real
"""
from __future__ import annotations

import argparse
import csv
import io
import json
import re
import textwrap
from collections import Counter
from dataclasses import dataclass
from pathlib import Path

import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.colors import to_hex, to_rgb  # noqa: E402
from matplotlib.font_manager import FontProperties  # noqa: E402
from matplotlib.patches import FancyBboxPatch, Polygon  # noqa: E402

from consulttrace.report import deck_lib as D  # noqa: E402
from consulttrace.report import final_examples as E  # noqa: E402
from consulttrace.report import final_figures as F  # noqa: E402

ROOT = F.ROOT
OUT = ROOT / "visuals"
FILES = {"synthetic": "example_synthetic_note.png", "input_output": "example_input_output.png",
         "real": "example_real_note_before_after.png"}
WIDTH, DPI, MIN_PT, M = 12.0, 150, 11.0, 0.4          # figure width (in), resolution, smallest text (pt), margin (in)
SANS, MONO = ["Aptos", "DejaVu Sans"], ["Menlo", "DejaVu Sans Mono"]
SYN_NOTE = "syn-cardiology-00022"   # the note of the former midterm figure: one drug under four labels
REAL_NOTE = "mts-3198"              # the real_dev note of the former midterm figure (its plan section mixes labels)
SCENARIOS, NOTES = Path("data/synthetic/v1/scenarios.jsonl"), Path("data/synthetic/v1/notes_final.jsonl")
EX_SYN, EX_DEV = Path(F.REL["ex_syn"]), Path(F.REL["ex_dev"])
THRESHOLDS = Path("results/final/tables/thresholds.csv")
PREDICTIONS = Path("results/predictions")
REAL_META, REAL_NOTES = Path("data/processed/real80_notes_meta.jsonl"), Path("data/real/real80.jsonl")
PANEL_DEV = Path("data/real/labels/real80_panel_dev.jsonl")   # AI-panel labels of the real_dev statements (no text)
MAX_RUN = E.MAX_SHARED   # consecutive words of a real note that may be shown (D35/D36: under six)
FOCUS = E.PLAN_SECTION   # the plan-type sections of the real note, shown statement by statement


def _hex(h: str) -> str:
    return h if h.startswith("#") else f"#{h}"


def tint(color: str, a: float) -> str:
    """`color` at opacity `a` over white."""
    return to_hex(tuple(1 - a + a * c for c in to_rgb(color)))


NAVY, DARK, SLATE, TEAL = F.NAVY, F.DARK, F.SLATE, F.TEAL
PANEL, PANEL_TEAL, BORDER, BORDER_TEAL = (_hex(x) for x in (D.PANEL, D.PANEL_TEAL, D.BORDER, D.BORDER_TEAL))
GOOD, BAD = _hex(D.LABEL_COLORS["CRITICAL"]), F.RED            # a right / a wrong decision
BAD_FILL, BAD_BORDER = tint(BAD, 0.12), tint(BAD, 0.35)
CHIP_FILL = "#F3F6F8"   # the label chips of deck_lib.Deck.chip
CREDIT = E.CREDIT.split(";")[0]   # "Real notes: MTSamples.com (https://www.mtsamples.com), shared for educational purposes"
LABEL_SOURCE = {"default": "default label", "section_rule": "section rule", "audit": "audit relabel",
                "kb_correction_v1": "knowledge-base correction"}


# ------------------------------------------------------------------------------------------------------------ numbers
SUP = str.maketrans("0123456789-", "⁰¹²³⁴⁵⁶⁷⁸⁹⁻")


def sci(x: float, nd: int = 1) -> str:
    m, e = f"{x:.{nd}e}".split("e")
    return f"{m} × 10{str(int(e)).translate(SUP)}"


def fmt_thr(x) -> str:
    """A threshold: three significant digits; scientific notation below 0.01."""
    return "—" if x is None else (sci(x) if x < 0.01 else f"{x:.3g}")


def fmt_p(x) -> str:
    """A score: three decimals, more where 0.99996 would read 1.000; scientific notation below 0.01."""
    if x is None:
        return "—"
    if x < 0.01:
        return sci(x)
    for nd in range(3, 7):
        s = f"{x:.{nd}f}"
        if float(s) < 1 or x >= 1:
            break
    return s


# --------------------------------------------------------------------------------------------------------- inputs
def _jsonl(path: Path) -> list[dict]:
    return [json.loads(x) for x in path.read_text(encoding="utf-8").splitlines() if x.strip()]


def _lines_with(path: Path, needle: str) -> list[dict]:
    """The JSON lines of a large file that contain `needle` (a substring test before any parsing)."""
    with open(path, encoding="utf-8") as fh:
        return [json.loads(x) for x in fh if needle in x]


def _sid_num(sid: str) -> int:
    return int(sid.rsplit("#", 1)[1])


def scenario(root: Path, note_id: str) -> dict:
    return next(s for s in _lines_with(root / SCENARIOS, f'"{note_id}"') if s.get("scenario_id") == note_id)


def statements(root: Path, note_id: str) -> list[dict]:
    rows = [r for r in _lines_with(root / E.SYN_STATEMENTS, f'"{note_id}#') if r.get("note_id") == note_id]
    return sorted(rows, key=lambda r: _sid_num(r["statement_id"]))


def real_splits(root: Path) -> dict[str, str]:
    """note id -> split of the 80 real notes, from the text-free metadata file."""
    return {r["id"]: r["split"] for r in _jsonl(root / REAL_META)}


def check_real_dev(note_id: str, splits: dict[str, str]) -> None:
    if splits.get(note_id) != "real_dev":
        raise SystemExit(f"{note_id}: not a real_dev note (D35: a figure never shows a real_test note)")


def named_test_notes(strings, splits: dict[str, str]) -> list[str]:
    """The real_test note ids named anywhere in `strings` (an id mts-N matches "mts-N" and "mts-N#5", not "mts-N0")."""
    text = "\n".join(strings)
    return sorted(i for i, sp in splits.items() if sp == "real_test" and re.search(rf"(?<![\w-]){re.escape(i)}(?!\w)", text))


def thresholds_csv(root: Path) -> dict[str, float]:
    p = root / THRESHOLDS
    if not p.exists():
        return {}
    with open(p, encoding="utf-8") as fh:
        return {r["system"]: float(r["real_dev"]) for r in csv.DictReader(fh) if r.get("real_dev")}


def member_config(root: Path, member: str) -> dict:
    p = root / PREDICTIONS / member.split("@")[0] / "config.json"
    return json.loads(p.read_text(encoding="utf-8")) if p.exists() else {}


# ----------------------------------------------------------------------------------------------- real-note excerpts
@dataclass
class Unit:
    """One segment of a real note: a section header or a statement (consulttrace.segment.Statement)."""
    idx: int
    text: str
    is_header: bool
    section: str = ""


def n_words(s: str) -> int:
    """Words as the publication check counts them (final_examples.tokens: '78-year-old' is three)."""
    return len(E.tokens(s))


def cut_words(text: str, limit: int) -> tuple[str, bool]:
    """The longest start of `text` (whole words) with at most `limit` words; True when words were dropped."""
    words, k, n = text.split(), 0, 0
    while k < len(words) and n + n_words(words[k]) <= limit:
        n += n_words(words[k])
        k += 1
    return " ".join(words[:k]), k < len(words)


def _ellipsis(s: str) -> str:
    return (s.rstrip(",;:") + "…") if s else "…"


def excerpts(units: list[Unit], max_run: int = MAX_RUN, full_need: int = 3) -> list[str]:
    """What may be shown of each unit of a contiguous stretch of a real note: headers in full, every statement cut to its
    first words, so that no run of more than `max_run` consecutive words of the note is shown, across units too. A short
    statement is shown whole only when the next unit keeps room (a following header and two words, or `full_need` words of
    the next statement)."""
    out, run = [], 0
    for i, u in enumerate(units):
        budget = max_run - run
        if u.is_header:
            s, dropped = cut_words(u.text, budget)
            out.append(_ellipsis(s) if dropped else s)
            run = 0 if dropped else run + n_words(u.text)
            continue
        nxt, need = i + 1, 0
        while nxt < len(units) and units[nxt].is_header:
            need += n_words(units[nxt].text)
            nxt += 1
        if nxt > i + 1:
            need += 2
        elif nxt < len(units):
            need = min(full_need, n_words(units[nxt].text))
        t = n_words(u.text)
        if t + need <= budget:
            out.append(u.text)
            run += t
            continue
        s, dropped = cut_words(u.text, budget)
        if not dropped:   # it fits, but showing it whole leaves no room for the next unit: drop its last word
            s = " ".join(u.text.split()[:-1])
        out.append(_ellipsis(s))
        run = 0
    return out


def check_excerpt(shown: str, note_text: str, what: str) -> None:
    k = E.longest_shared_span(shown, note_text)
    if k > MAX_RUN:
        raise SystemExit(f"publication rule (D35/D36): {what} shows {k} consecutive words of its note (at most {MAX_RUN})")


def locate(raw: str, units: list[Unit]) -> list[tuple[int, int]]:
    """The character span of every unit in the raw CSV cell (units in note order; whitespace may differ)."""
    spans, pos = [], 0
    for u in units:
        m = re.compile(r"[\s,]+".join(re.escape(w) for w in u.text.split())).search(raw, pos)
        if not m:
            raise SystemExit(f"{REAL_NOTE}#{u.idx}: not found in the raw MTSamples cell")
        spans.append((m.start(), m.end()))
        pos = m.end()
    return spans


# --------------------------------------------------------------------------------------------------------- canvas
class Canvas:
    """A figure measured in inches from the top-left corner (x right, y down). Text is laid out word by word with the
    renderer's metrics, so that it wraps exactly at a given width; the figure is cropped to its content when saved."""

    def __init__(self, width: float = WIDTH, height: float = 30.0):
        F._style()
        self.w, self.h0 = width, height
        self.fig = plt.figure(figsize=(width, height), dpi=DPI)
        self.ax = self.fig.add_axes((0, 0, 1, 1))
        self.ax.set_xlim(0, width)
        self.ax.set_ylim(height, 0)
        self.ax.axis("off")
        self.r = self.fig.canvas.get_renderer()
        self.bottom = 0.0
        self.strings: list[str] = []   # every text drawn (checked for real_test ids)
        self._w: dict = {}

    # ---------------------------------------------------------------- text
    def prop(self, size: float, bold=False, italic=False, mono=False) -> FontProperties:
        if size < MIN_PT:
            raise ValueError(f"{size} pt text: the smallest allowed is {MIN_PT} pt")
        return FontProperties(family=MONO if mono else SANS, size=size, weight="bold" if bold else "normal",
                              style="italic" if italic else "normal")

    def tw(self, s: str, p: FontProperties) -> float:
        key = (s, p.get_size_in_points(), p.get_weight(), p.get_style(), tuple(p.get_family()))
        if key not in self._w:
            self._w[key] = self.r.get_text_width_height_descent(s, p, ismath=False)[0] / DPI
        return self._w[key]

    def ascent(self, p: FontProperties) -> float:
        _, h, d = self.r.get_text_width_height_descent("lp", p, ismath=False)
        return (h - d) / DPI

    def rich(self, x, y, w, runs, size=12.0, color=DARK, line=1.32, draw=True, align="left", **base) -> float:
        """Word-wrapped text from top `y` in a column of width `w`; runs: str or (text, style) with the style keys bold,
        italic, mono, color, size; "\\n" breaks a line. Returns the height used (inches)."""
        lines, cx, space = [[]], 0.0, 0.0
        for run in ([runs] if isinstance(runs, (str, tuple)) else runs):
            text, st = (run, {}) if isinstance(run, str) else run
            st = {**base, **st}
            p = self.prop(st.get("size", size), st.get("bold", False), st.get("italic", False), st.get("mono", False))
            col = st.get("color", color)
            sp = self.tw("a a", p) - self.tw("aa", p)
            for k, part in enumerate(str(text).split("\n")):
                if k:
                    lines.append([])
                    cx, space = 0.0, 0.0
                for tok in re.split(r"( +)", part):
                    if not tok:
                        continue
                    if tok[0] == " ":
                        space += sp * len(tok)
                        continue
                    ww = self.tw(tok, p)
                    if lines[-1] and cx + space + ww > w + 1e-6:
                        lines.append([])
                        cx, space = 0.0, 0.0
                    if not lines[-1]:
                        space = 0.0
                    lines[-1].append((cx + space, tok, p, col, ww))
                    cx += space + ww
                    space = 0.0
        lh = size * line / 72
        asc = self.ascent(self.prop(size, **{k: base[k] for k in ("bold", "italic", "mono") if k in base}))
        if draw:
            for i, ln in enumerate(lines):
                shift = 0.0
                if ln and align != "left":
                    used = ln[-1][0] + ln[-1][4]
                    shift = (w - used) / (2 if align == "center" else 1)
                for dx, tok, p, col, _ in ln:
                    self.ax.text(x + shift + dx, y + asc + i * lh, tok, fontproperties=p, color=col, ha="left",
                                 va="baseline", parse_math=False, zorder=3)
            self.strings.append(" ".join(tok for ln in lines for _, tok, _, _, _ in ln))
        h = (len(lines) - 1) * lh + size * 1.18 / 72
        if draw:
            self.bottom = max(self.bottom, y + h)
        return h

    def label(self, x, y, s, size=12.0, color=DARK, ha="left", va="center", **st) -> None:
        """One line of text, no wrapping."""
        self.ax.text(x, y, s, fontproperties=self.prop(size, **st), color=color, ha=ha, va=va, parse_math=False, zorder=3)
        self.strings.append(s)

    # ---------------------------------------------------------------- shapes
    def box(self, x, y, w, h, fill=PANEL, edge=BORDER, lw=1.0, r=0.1, z=1) -> None:
        self.ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle=f"round,pad=0,rounding_size={r}", fc=fill,
                                         ec=edge or "none", lw=lw if edge else 0, zorder=z))
        self.bottom = max(self.bottom, y + h)

    def hline(self, x0, x1, y, color=BORDER, lw=1.0) -> None:
        self.ax.plot([x0, x1], [y, y], color=color, lw=lw, solid_capstyle="butt", zorder=2)

    def chip(self, x, y, w, lab: str, h=0.3, size=11.5, text: str | None = None) -> None:
        """A label chip in the deck's style (light fill, bold label name in the label's colour)."""
        col = _hex(D.CHIP_TEXT.get(lab, D.LABEL_COLORS.get(lab, D.TEAL)))
        self.box(x, y, w, h, fill=CHIP_FILL, edge=None, r=0.05, z=2)
        self.label(x + w / 2, y + h / 2, text or D.LABEL_NAMES.get(lab, lab), size=size, color=col, ha="center",
                   bold=True)

    def arrow(self, x, y, w=0.34, h=0.42, color=TEAL) -> None:
        """The deck's block arrow pointing right; (x, y) = top-left corner."""
        pts = [(x, y + 0.3 * h), (x + 0.55 * w, y + 0.3 * h), (x + 0.55 * w, y), (x + w, y + h / 2),
               (x + 0.55 * w, y + h), (x + 0.55 * w, y + 0.7 * h), (x, y + 0.7 * h)]
        self.ax.add_patch(Polygon(pts, closed=True, fc=color, ec="none", zorder=3))

    # ---------------------------------------------------------------- page
    def header(self, title: str, subtitle: str) -> float:
        y = 0.3
        y += self.rich(M, y, self.w - 2 * M, (title, {"bold": True, "color": NAVY}), size=19) + 0.1
        y += self.rich(M, y, self.w - 2 * M, (subtitle, {"color": SLATE}), size=12.5) + 0.14
        self.hline(M, self.w - M, y)
        return y + 0.2

    def footer(self, y: float, lines: list) -> float:
        for ln in lines:
            y += self.rich(M, y, self.w - 2 * M, ln, size=11, color=SLATE) + 0.06
        return y

    def save(self, path: Path, pad: float = 0.3) -> Path:
        h = self.bottom + pad
        if h > self.h0:
            raise RuntimeError(f"{path.name}: content of {h:.1f} in exceeds the canvas")
        self.fig.set_size_inches(self.w, h)
        self.ax.set_ylim(h, 0)
        buf = io.BytesIO()
        self.fig.savefig(buf, format="png", dpi=DPI, facecolor="white")
        plt.close(self.fig)
        from PIL import Image
        path.parent.mkdir(parents=True, exist_ok=True)
        to_palette(Image.open(buf).convert("RGB")).save(path, optimize=True, dpi=(DPI, DPI))
        return path

    def close(self) -> None:
        plt.close(self.fig)


def to_palette(rgb, n: int = 256, exact: int = 64):
    """A 256-colour copy of an RGB image, a third of the PNG size: the `exact` most frequent colours (fills, text) are kept
    exactly, the rest come from a MAXCOVERAGE palette, and every colour maps to its nearest palette colour."""
    from PIL import Image
    a = np.asarray(rgb)
    uniq, inv, cnt = np.unique(a.reshape(-1, 3), axis=0, return_inverse=True, return_counts=True)
    pal = uniq
    if len(uniq) > n:
        q = rgb.quantize(colors=n - exact, method=Image.Quantize.MAXCOVERAGE, dither=Image.Dither.NONE)
        pal = np.vstack([uniq[np.argsort(-cnt)[:exact]], np.array(q.getpalette()[:3 * (n - exact)]).reshape(-1, 3)])
    d = ((uniq[:, None, :].astype(np.int32) - pal[None, :, :].astype(np.int32)) ** 2).sum(-1)
    img = Image.fromarray(d.argmin(1)[inv.ravel()].reshape(a.shape[:2]).astype(np.uint8), "P")
    img.putpalette(pal.astype(np.uint8).ravel().tolist())
    return img


def _num_word(n: int) -> str:
    return D.NUM_WORDS.get(n, str(n))


def _generator(name: str) -> str:
    """gemma-4-26b-a4b -> Gemma-4-26B-A4B, gpt-oss-120b -> gpt-oss-120B (the sizes in capitals)."""
    parts = [p.upper() if re.fullmatch(r"a?\d+(\.\d+)?b", p) else p for p in str(name).split("-")]
    if parts and parts[0] != "gpt":
        parts[0] = parts[0][:1].upper() + parts[0][1:]
    return "-".join(parts)


# ---------------------------------------------------------------------------------------- 1. one drug, four labels
def entity_group(items: list[dict]):
    """The CRITICAL item whose entity (drug, test) the most look-alike labels share: (n labels, item, look-alikes)."""
    best = None
    for crit in (it for it in items if it["label"] == "CRITICAL" and it.get("entity")):
        look = [it for it in items if it["label"] != "CRITICAL" and it.get("entity") == crit["entity"]]
        n = len({it["label"] for it in look})
        if n and (best is None or n > best[0]):
            best = (n, crit, look)
    return best


def fig_synthetic(root: Path = ROOT) -> Canvas:
    scen = scenario(root, SYN_NOTE)
    rows = statements(root, SYN_NOTE)
    note = next(n for n in _lines_with(root / NOTES, f'"{SYN_NOTE}"') if n.get("note_id") == SYN_NOTE)
    if scen.get("split") != "dev" or any(r["split"] != "dev" for r in rows):
        raise SystemExit(f"{SYN_NOTE}: not a synthetic dev note")
    group = entity_group(scen["items"])
    if not group:
        raise SystemExit(f"{SYN_NOTE}: no entity shared by a CRITICAL item and its look-alikes")
    n_look, crit, look = group
    kind = "drug" if str(crit.get("type", "")).startswith("MED") else "item"
    by_item: dict[str, list[dict]] = {}
    for r in rows:
        if r.get("item_id"):
            by_item.setdefault(r["item_id"], []).append(r)
    in_group = [crit] + look
    rest = [it for it in scen["items"] if it not in in_group]
    style = scen["style"]
    lo, hi = style.get("length_words") or (None, None)

    cv = Canvas()
    y = cv.header(f"One {kind}, {_num_word(n_look + 1)} labels: what the sampler fixed, what the LLM wrote",
                  f"Synthetic dev note {SYN_NOTE}: the sampler fixes every item and its label before an LLM writes the "
                  f"note; the look-alikes share the {kind} ({crit['entity']}) with the action item, so only timing and "
                  "status tell the labels apart.")
    # the scenario
    x, w = M, WIDTH - 2 * M
    body = [[("SCENARIO · " + scen["specialty_display"].upper() + " · SYNTHETIC DEV SPLIT", {"bold": True, "color": TEAL,
                                                                                            "size": 11.5})],
            [(scen["archetype_title"], {"bold": True, "color": NAVY, "size": 14.5})],
            [("Consult question: ", {"bold": True, "color": NAVY}), scen["consult_question"] + ". ",
             ("Patient: ", {"bold": True, "color": NAVY}),
             f"{scen['age']}-year-old {scen['sex']}, {scen['admission_context']}."],
            [("Style: ", {"bold": True, "color": SLATE}),
             (f"{style['format'].replace('_', ' ')} · {style['length']}"
              + (f" ({lo}–{hi} words)" if lo and hi else "") + f" · {style['abbreviation']} abbreviations · plan section "
              f"{style.get('plan_section', '—')} · written by {_generator(note['generator'])}: {note['n_words']} words, "
              f"{len(rows)} statements", {"color": SLATE})]]
    hs = [cv.rich(x + 0.2, 0, w - 0.4, ln, draw=False) for ln in body]
    gaps = [0.08, 0.1, 0.08]
    h = 0.16 + sum(hs) + sum(gaps) + 0.14
    cv.box(x, y, w, h, fill=PANEL)
    yy = y + 0.16
    for ln, hh, g in zip(body, hs, gaps + [0]):
        cv.rich(x + 0.2, yy, w - 0.4, ln)
        yy += hh + g
    y += h + 0.28

    # the table: label | scenario item | -> | sentence(s) in the note
    xc, wc = M + 0.15, 1.85
    xs, ws = xc + wc + 0.25, 3.7
    xa = xs + ws + 0.12
    xn = xa + 0.5
    wn = WIDTH - M - 0.15 - xn
    for xx, ww, t in ((xc, wc, "LABEL"), (xs, ws, "SCENARIO ITEM (fixed by the sampler)"),
                      (xn, wn, "SENTENCE IN THE NOTE (written by the LLM)")):
        cv.rich(xx, y, ww, (t, {"bold": True, "color": SLATE}), size=11)
    y += 0.32

    def row(it: dict, y: float) -> float:
        """One scenario item and the sentence(s) written from it; returns the row height."""
        sts = by_item.get(it["item_id"]) or []
        lab = sts[0]["type"] if sts else it["label"]
        sub = sts[0].get("subtype") if sts and lab == "CRITICAL" else None
        cv.chip(xc, y, wc, lab)
        h_chip = 0.36 + cv.rich(xc, y + 0.36, wc, (f"item {it['item_id']}" + (
            f" · {F.SUBTYPE_NAMES.get(sub, sub)}" if sub else ""), {"color": SLATE}), size=11, align="center")
        h1 = cv.rich(xs, y, ws, it["content"])
        h_left = h1 + 0.05 + cv.rich(xs, y + h1 + 0.05, ws, (f"planned in {it['section']} · phrasing: {it['phrasing']}",
                                                             {"color": SLATE}), size=11)
        cv.arrow(xa, y + 0.02, w=0.34, h=0.3)
        yr = y
        for k, r in enumerate(sts):
            if k:
                yr += 0.12
            yr += cv.rich(xn, yr, wn, (r["text"], {"color": NAVY}))
            relabel = ("" if r["label_source"] == "planted"
                       else f" · label by {LABEL_SOURCE.get(r['label_source'], r['label_source'])}")
            yr += 0.05 + cv.rich(xn, yr + 0.05, wn, (f"statement #{_sid_num(r['statement_id'])} · {r['section']}{relabel}",
                                                     {"color": SLATE}), size=11)
        if not sts:
            yr += cv.rich(xn, yr, wn, ("not written: the item is missing from the note", {"italic": True, "color": SLATE}))
        return max(h_chip, h_left, yr - y)

    # the entity group on a teal band, then the rest of the scenario
    top = y
    y += 0.14
    y += cv.rich(xc, y, WIDTH - 2 * M - 0.3, [(f"SAME {kind.upper()}, {_num_word(n_look + 1).upper()} LABELS · ",
                                               {"bold": True, "color": TEAL, "size": 11.5}),
                                              (crit["entity"], {"bold": True, "color": NAVY, "size": 11.5}),
                                              ("  — only the CRITICAL item is an action for the family doctor",
                                               {"color": SLATE, "size": 11.5})]) + 0.14
    for i, it in enumerate(in_group):
        if i:
            cv.hline(xc, WIDTH - M - 0.15, y - 0.1, color=BORDER_TEAL)
        y += row(it, y) + 0.2
    cv.box(M, top, WIDTH - 2 * M, y - top - 0.02, fill=PANEL_TEAL, edge=BORDER_TEAL, z=0)
    y += 0.16
    y += cv.rich(xc, y, WIDTH - 2 * M - 0.3, ("THE OTHER ITEMS OF THE SCENARIO", {"bold": True, "color": SLATE}),
                 size=11.5) + 0.14
    for i, it in enumerate(rest):
        if i:
            cv.hline(xc, WIDTH - M - 0.15, y - 0.1)
        y += row(it, y) + 0.2
    # the statements around the planted items
    other = [r for r in rows if not r.get("item_id")]
    groups: dict[tuple, list] = {}
    for r in other:
        groups.setdefault((r["type"], r["label_source"]), []).append(r)
    parts = [f"{len(rs)} {D.LABEL_NAMES.get(t, t)} ("
             + ("narrative, examination and data" if src == "default" else
                f"{LABEL_SOURCE.get(src, src)}: " + ", ".join(sorted({r['section'] for r in rs}))) + ")"
             for (t, src), rs in sorted(groups.items(), key=lambda kv: -len(kv[1]))]
    y += 0.02
    y += cv.rich(M, y, WIDTH - 2 * M, [(f"+ {len(other)} statements around them, not planted: ", {"bold": True,
                                                                                                "color": NAVY}),
                                       (", ".join(parts[:-1]) + (" and " if len(parts) > 1 else "") + parts[-1] + ".",
                                        {})], size=12) + 0.16
    cv.footer(y, [[("Sources: ", {"bold": True}),
                   f"{SCENARIOS} (scenario), {E.SYN_STATEMENTS} (statements and labels), {NOTES} (word count). "
                   "Synthetic text, shown in full."]])
    if found := named_test_notes(cv.strings, real_splits(root)):
        raise SystemExit(f"{FILES['synthetic']}: names real_test note(s) {found}")
    return cv


# --------------------------------------------------------------------------------- 2. model input -> output
def bert_input(r: dict) -> tuple[str, str]:
    """The Bio_ClinicalBERT input pair of a statement (= models.bert_classifier.StmtDS; the tokenizer adds [CLS], [SEP])."""
    return f"{(r.get('section') or 'NONE').lower()} | {r['text']}", f"{r.get('prev_text', '')} [...] {r.get('next_text', '')}"


def lora_fields(r: dict) -> tuple[str, list[tuple[str, str]], str]:
    """The LoRA-Qwen prompt of a statement (models.lora_qwen.prompt): its first line, the (field, value) pairs and the
    question."""
    from consulttrace.models.lora_qwen import prompt
    head, question = prompt(r).split("\n\n", 1)
    first, *rest = head.split("\n")
    return first, [tuple(ln.split(": ", 1)) for ln in rest], question


def example_systems(syn: dict, dev: dict, root: Path) -> list[dict]:
    """The final systems of both example files (the same systems and thresholds), checked against thresholds.csv."""
    out, csv_thr = [], thresholds_csv(root)
    for role, s in (syn.get("systems") or {}).items():
        d = (dev.get("systems") or {}).get(role) or {}
        if d.get("system") != s.get("system") or d.get("threshold_real_dev") != s.get("threshold_real_dev"):
            raise SystemExit(f"{role}: the example files disagree on the system or its threshold (final_examples)")
        thr = s.get("threshold_real_dev")
        if thr is not None and role in csv_thr and round(csv_thr[role], 6) != round(thr, 6):
            raise SystemExit(f"{role}: real-dev threshold {thr} in {EX_SYN}, {csv_thr[role]} in {THRESHOLDS}: rerun "
                             "python -m consulttrace.report.final_examples")
        members = list(s.get("members") or [])
        seeds = sorted({int(m) for x in members for m in re.findall(r"_s(\d+)", x)})
        cfg = member_config(root, members[0]) if members else {}
        name = s.get("system")
        out.append({"role": role, "system": name, "thr": thr, "members": members, "seeds": seeds, "cfg": cfg,
                    "head": F.DISPLAY.get(role, (role, role))[1], "tag": F.VARIANT_TAG.get(name, name),
                    # the base model under the column head ("final BERT (label smoothing)" -> Bio_ClinicalBERT)
                    "long": F.DISPLAY.get(role.removesuffix("_best"), F.DISPLAY.get(name, (name, name)))[0],
                    "name": F.DISPLAY.get(name, (name, name))[1]})
    if not out:
        raise SystemExit(f"{EX_SYN}: no systems")
    return out


def fig_input_output(root: Path = ROOT, dev_case: str | None = None) -> Canvas:
    syn = json.loads((root / EX_SYN).read_text(encoding="utf-8"))
    dev = json.loads((root / EX_DEV).read_text(encoding="utf-8"))
    splits = real_splits(root)
    systems = example_systems(syn, dev, root)
    main = [s for s in syn["statements"] if s.get("main")]
    cases = [c for c in dev["cases"] if (c["statement_id"] == dev_case if dev_case else c.get("main"))]
    if not main or not cases:
        raise SystemExit(f"no main synthetic statement in {EX_SYN} or no case {dev_case or '(main)'} in {EX_DEV}")
    case = cases[0]
    if case.get("phase") != "real_dev" or "text" in case:
        raise SystemExit(f"{case['statement_id']}: only a paraphrased real_dev case may be shown (D35)")
    check_real_dev(case["note_id"], splits)
    note = syn["note"]
    first = next(r for r in _lines_with(root / E.SYN_STATEMENTS, f'"{main[0]["statement_id"]}"')
                 if r["statement_id"] == main[0]["statement_id"])
    intro, fields, question = lora_fields(first)
    scen_items = {it["item_id"]: it for it in scenario(root, note["note_id"]).get("items") or []}
    n_dev = (next(iter(dev.get("dev_totals", {}).values()), {}) or {}).get("n_statements")

    cv = Canvas()
    y = cv.header("Model input → output: the final BERT and LoRA systems",
                  "Each statement goes in with its section and its neighbours; each final system returns P(CRITICAL), the "
                  f"mean of its {_num_word(len(systems[0]['seeds']))} training seeds, and flags the statement at or above "
                  "its real-dev threshold · ✓ right, ✗ wrong (against the planted label in A, the AI-panel label in B)")
    xi, wi = M, 6.4
    ncol = len(systems)
    xo0 = xi + wi + 0.3
    wcol = (WIDTH - M - xo0 - 0.2 * (ncol - 1)) / ncol
    xcol = [xo0 + k * (wcol + 0.2) for k in range(ncol)]
    cv.rich(xi, y + 0.1, wi, ("INPUT · AS THE MODELS READ IT", {"bold": True, "color": SLATE}), size=11)
    hh = 0.0
    for xx, s in zip(xcol, systems):
        flag = f"flag if ≥ {fmt_thr(s['thr'])}" if s["thr"] is not None else "its own answer"
        yy = y + cv.rich(xx, y, wcol, (f"{s['head']} ({s['tag']})", {"bold": True, "color": NAVY}), size=13,
                         align="center") + 0.02
        for t in (s["long"], (f"{_num_word(len(s['seeds']))} seeds · " if s["seeds"] else "") + flag):
            yy += cv.rich(xx, yy, wcol, (t, {"color": SLATE}), size=11.5, align="center") + 0.01
        hh = max(hh, yy - y)
    y += hh + 0.22

    def badge(x, y, w, h, dec: dict | None, rank: int | None = None) -> None:
        if not dec:
            cv.box(x, y, w, h, fill=PANEL, edge=BORDER, r=0.08)
            cv.label(x + w / 2, y + h / 2, "—", size=13, color=SLATE, ha="center")
            return
        ok = dec.get("correct")
        col = GOOD if ok else BAD
        cv.box(x, y, w, h, fill=PANEL_TEAL if ok else BAD_FILL, edge=BORDER_TEAL if ok else BAD_BORDER, r=0.08)
        lines = [[(fmt_p(dec["score"]) if dec.get("score") is not None else "", {"bold": True, "size": 16})],
                 [("flagged" if dec["flagged"] else "not flagged", {"bold": bool(dec["flagged"])}),
                  ("  " + ("✓" if ok else "✗"), {"bold": True})]]
        if rank:
            lines.append([(f"rank {rank:,}" + (f" of {n_dev:,}" if n_dev else ""), {"color": SLATE, "size": 11})])
        lines = [ln for ln in lines if ln[0][0]]
        hs = [cv.rich(x, 0, w, ln, size=12.5, color=col, draw=False) for ln in lines]
        yy = y + (h - sum(hs) - 0.04 * (len(hs) - 1)) / 2
        for ln, hl in zip(lines, hs):
            cv.rich(x, yy, w, ln, size=12.5, color=col, align="center")
            yy += hl + 0.04

    def input_box(y, chip, chip_note, fields, intro=None, question=None, extra=None) -> float:
        """The prompt fields in a box; returns its height."""
        body = [[(intro, {"italic": True, "color": SLATE, "size": 11})]] if intro else []
        body += [[(f"{k}: ", {"bold": True, "color": NAVY if k.startswith("STATEMENT") else SLATE}),
                  (v, {"bold": k.startswith("STATEMENT"), "color": NAVY if k.startswith("STATEMENT") else DARK,
                       "italic": v.startswith("‹")})] for k, v in fields]
        if question:
            body.append([(question, {"italic": True, "color": SLATE, "size": 11})])
        if extra:
            body.append(extra)
        hs = [cv.rich(xi + 0.18, 0, wi - 0.36, ln, draw=False) for ln in body]
        h = 0.14 + 0.32 + 0.12 + sum(hs) + 0.07 * (len(hs) - 1) + 0.16
        cv.box(xi, y, wi, h, fill=PANEL, edge=BORDER)
        wc = max(1.75, cv.tw(D.LABEL_NAMES.get(chip, chip), cv.prop(11.5, bold=True)) + 0.3)
        cv.chip(xi + 0.18, y + 0.14, wc, chip)
        cv.rich(xi + 0.18 + wc + 0.14, y + 0.14 + 0.06, wi - wc - 0.5, (chip_note, {"color": SLATE}), size=11.5)
        yy = y + 0.14 + 0.32 + 0.12
        for ln, hl in zip(body, hs):
            cv.rich(xi + 0.18, yy, wi - 0.36, ln)
            yy += hl + 0.07
        return h

    # A: the synthetic note
    y += cv.rich(xi, y, WIDTH - 2 * M, [("A · SYNTHETIC DEV NOTE ", {"bold": True, "color": TEAL}),
                                        (note["note_id"], {"bold": True, "color": NAVY}),
                                        (f" · {note.get('archetype_title', '')} · written by "
                                         f"{_generator(note.get('generator', ''))} · planted labels",
                                         {"color": SLATE})], size=11.5) + 0.12
    s0 = main[0]
    sub0 = f" · {F.SUBTYPE_NAMES.get(s0['subtype'], s0['subtype'])}" if s0.get("subtype") else ""
    h = input_box(y, s0["label"], f"planted{sub0} · statement #{_sid_num(s0['statement_id'])} · item {s0['item_id']}",
                  fields, intro=intro, question=question)
    for xx, s in zip(xcol, systems):
        badge(xx, y + (h - 0.95) / 2, wcol, 0.95, s0["decisions"].get(s["role"]))
    y += h + 0.16
    crit_item = scen_items.get(s0.get("item_id")) or {}
    for s1 in main[1:]:
        it = scen_items.get(s1.get("item_id")) or {}
        same = (it.get("entity") and it.get("entity") == crit_item.get("entity") and s1.get("matched_entity"))
        meta = (f"same section · item {s1['item_id']}, {s1.get('phrasing', '')}"
                + (f" · same {'drug' if str(crit_item.get('type', '')).startswith('MED') else 'entity'} "
                   f"({it['entity']}) as #{_sid_num(s0['statement_id'])}" if same else ""))
        wc = 1.75
        t1 = [(f"#{_sid_num(s1['statement_id'])}  ", {"bold": True, "color": SLATE}), (s1["text"], {"color": NAVY})]
        ht = cv.rich(xi + wc + 0.18, 0, wi - wc - 0.18, t1, draw=False)
        hm = cv.rich(xi + wc + 0.18, 0, wi - wc - 0.18, (meta, {"color": SLATE}), size=11, draw=False)
        hrow = max(0.8, ht + 0.05 + hm)
        cv.chip(xi, y + 0.02, wc, s1["label"])
        cv.rich(xi + wc + 0.18, y, wi - wc - 0.18, t1)
        cv.rich(xi + wc + 0.18, y + ht + 0.05, wi - wc - 0.18, (meta, {"color": SLATE}), size=11)
        for xx, s in zip(xcol, systems):
            badge(xx, y + (hrow - 0.72) / 2, wcol, 0.72, s1["decisions"].get(s["role"]))
        y += hrow + 0.14
    bert = next((s for s in systems if s["role"].startswith("bert")), None)
    lora = next((s for s in systems if s["role"].startswith("lora")), None)
    a, b = bert_input({"section": first["section"], "text": "<statement>", "prev_text": "<previous>",
                       "next_text": "<next>"})
    how = []
    if lora:
        how.append(f"{lora['name']} reads this prompt in its chat template; its score is P(yes) / (P(yes) + P(no))")
    if bert:
        how.append(f"The {bert['head']} ({bert['tag']}) reads the same fields as “{a} [SEP] {b}”"
                   + (f" (up to {bert['cfg']['max_len']} tokens)" if bert["cfg"].get("max_len") else "")
                   + (f"; trained with label smoothing {bert['cfg']['label_smoothing']}, so its scores are compressed "
                      "and only their side of the threshold matters" if bert["cfg"].get("label_smoothing") else ""))
    y += cv.rich(xi, y, WIDTH - 2 * M, (". ".join(how) + ".", {"color": SLATE}), size=11) + 0.3

    # B: the real_dev case (paraphrase only)
    y += cv.rich(xi, y, WIDTH - 2 * M, [("B · REAL DEV NOTE ", {"bold": True, "color": TEAL}),
                                        (case["note_id"], {"bold": True, "color": NAVY}),
                                        (" · MTSamples.com · statement paraphrased by the authors · AI-panel label",
                                         {"color": SLATE})], size=11.5) + 0.12
    hidden = "‹not shown: MTSamples text›"
    fields_b = [(k, (case["section"] if k == "Section" else hidden if k != "STATEMENT" else case["paraphrase"]))
                for k, _ in fields]
    fields_b = [("STATEMENT (paraphrase)" if k == "STATEMENT" else k, v) for k, v in fields_b]
    err = str(case.get("error", "error")).replace("_", " ")
    sub_b = f" · {F.SUBTYPE_NAMES.get(case['panel_subtype'], case['panel_subtype'])}" if case.get("panel_subtype") else ""
    h = input_box(y, case["panel_label"], f"AI panel{sub_b} · statement #{_sid_num(case['statement_id'])}",
                  fields_b, extra=[(f"Likely cause of the {err} ", {"bold": True, "color": NAVY}),
                                   ("(a hypothesis, not tested): ", {"italic": True, "color": SLATE}), case["cause"]])
    for xx, s in zip(xcol, systems):
        dec = case["decisions"].get(s["role"])
        badge(xx, y + (h - 1.15) / 2, wcol, 1.15, dec, rank=(dec or {}).get("rank"))
    y += h + 0.24
    nseed = _num_word(len(systems[0]["seeds"]))
    cv.footer(y, [[("Sources: ", {"bold": True}),
                   f"{EX_SYN} and {EX_DEV} (python -m consulttrace.report.final_examples): scores = mean P(CRITICAL) of "
                   f"the {nseed} seeds of each registered final variant; thresholds = max F2 on the "
                   + (f"{n_dev:,} " if n_dev else "") + f"real_dev statements with AI-panel labels ({THRESHOLDS}); "
                   "rank = the statement's place among them by score."],
                  [(dev.get("credit") or E.CREDIT).rstrip(".") + "."]])
    if found := named_test_notes(cv.strings, splits):
        raise SystemExit(f"{FILES['input_output']}: names real_test note(s) {found}")
    return cv


# ------------------------------------------------------------------------------- 3. a real note before / after
def real_note(root: Path) -> dict | None:
    """The real_dev note REAL_NOTE with its segments and AI-panel labels, or None without the MTSamples text."""
    from consulttrace.gen.prompts import load_real_dev_notes
    from consulttrace.segment import SEGMENTER_VERSION, segment_note
    splits = real_splits(root)
    check_real_dev(REAL_NOTE, splits)
    try:
        notes = load_real_dev_notes(root / REAL_META, root / REAL_NOTES)   # parses real_dev lines only
    except (OSError, ValueError):
        return None
    note = next((n for n in notes if n["id"] == REAL_NOTE), None)
    if note is None or note.get("split") != "real_dev":
        return None
    units = [Unit(s.idx, s.text, s.is_header, s.section) for s in segment_note(note["text"])]
    labels = {r["statement_id"]: r for r in _jsonl(root / PANEL_DEV) if r["statement_id"].startswith(f"{REAL_NOTE}#")}
    if {f"{REAL_NOTE}#{u.idx}" for u in units if not u.is_header} != set(labels):
        raise SystemExit(f"{REAL_NOTE}: the segmentation ({SEGMENTER_VERSION}) does not match the statements of {PANEL_DEV}")
    return {"note": note, "units": units, "labels": labels, "splits": splits, "segmenter": SEGMENTER_VERSION}


def fig_real(root: Path = ROOT) -> Canvas | None:
    rn = real_note(root)
    if rn is None:
        return None
    note, units, labels = rn["note"], rn["units"], rn["labels"]
    raw = note["raw_text"]
    spans = locate(raw, units)
    stmts = [u for u in units if not u.is_header]
    headers = [u for u in units if u.is_header]
    # what is shown: the first two sections, then every section of the plan type (impression, recommendations, ...)
    focus0 = next((i for i, u in enumerate(units) if u.is_header and FOCUS.search(u.text.upper())), None)
    if focus0 is None:
        raise SystemExit(f"{REAL_NOTE}: no plan-type section")
    hdr = [i for i, u in enumerate(units) if u.is_header]
    blocks: list[tuple[int, int]] = []   # stretches of the note shown, each contiguous; adjacent stretches are merged
    for a, b in ((0, min(hdr[2] if len(hdr) > 2 else focus0, focus0)), (focus0, len(units))):
        if b > a:
            if blocks and blocks[-1][1] >= a:
                blocks[-1] = (blocks[-1][0], b)
            else:
                blocks.append((a, b))
    shown: dict[int, str] = {}
    for a, b in blocks:
        for i, s in zip(range(a, b), excerpts(units[a:b])):
            shown[i] = s
    # the raw cell, cut the same way (raw separators kept: ',' for a line break, 'HEADER: ,' inline)
    parts = []
    for a, b in blocks:
        prev_end = spans[a - 1][1] if a else 0
        parts.append("" if a == 0 else "… " if not parts else " […] ")
        for i in range(a, b):
            sep = raw[prev_end:spans[i][0]] if i > a or a == 0 else ""
            parts.append(sep if not re.search(r"[A-Za-z0-9]", sep) else " … ")
            parts.append(shown[i])
            prev_end = spans[i][1]
    if spans[-1][1] < len(raw.rstrip()):
        parts.append("…")
    before = re.sub(r"[\r\n\t]", " ", "".join(parts))
    note_text = raw
    check_excerpt(before, note_text, "the raw-cell excerpt")
    for a, b in blocks:
        check_excerpt(" ".join(shown[i] for i in range(a, b)), note_text, "the restored excerpt")
    for i, s in shown.items():
        check_excerpt(s, note_text, f"{REAL_NOTE}#{units[i].idx}")

    lab_count = Counter(labels[f"{REAL_NOTE}#{u.idx}"]["label"] for u in stmts)
    by_sec: dict[str, set] = {}
    for u in units[focus0:]:
        if not u.is_header:
            by_sec.setdefault(u.section, set()).add(labels[f"{REAL_NOTE}#{u.idx}"]["label"])
    plan_sec = max(by_sec, key=lambda sec: (bool(re.search(r"RECOMMEND|PLAN", sec.upper())), len(by_sec[sec])))
    cv = Canvas()
    y = cv.header("Before / after preprocessing: a real dev note",
                  f"Real dev note {REAL_NOTE} ({note['specialty'].replace('_', '-')}, MTSamples.com): one flattened CSV "
                  f"cell becomes {len(headers)} section headers and {len(stmts)} numbered statements, each labelled by the "
                  f"AI panel. Every statement is cut to at most {_num_word(MAX_RUN)} words (publication rule D35/D36).")
    xl, wl = M, 4.3                     # left: the raw cell, then what preprocessing does
    xa = xl + wl + 0.1
    xr = xa + 0.48                      # right: the restored note
    wr = WIDTH - M - xr
    pad, gap = 0.2, 0.2
    # the right panel: header lines and statement lines
    lines = []   # ("h", unit index) | ("s", unit index) | ("gap", text)
    prev = 0
    for a, b in blocks:
        mid = units[prev:a]   # the stretch not shown before this block
        mh = [u for u in mid if u.is_header]
        ms = [u for u in mid if not u.is_header]
        if mid:
            lines.append(("gap", f"#{mid[0].idx}–#{mid[-1].idx} · {len(mh)} more sections "
                                 f"({mh[0].text.rstrip(':')} … {mh[-1].text.rstrip(':')}), {len(ms)} statements"
                                 if mh else f"#{mid[0].idx}–#{mid[-1].idx} · {len(ms)} statements"))
        for i in range(a, b):
            lines.append(("h" if units[i].is_header else "s", i))
        prev = b
    lh = {"s": 0.35, "h": 0.33, "gap": 0.42}
    ka = [[("AFTER · SECTIONS RESTORED, STATEMENTS NUMBERED", {"bold": True, "color": TEAL, "size": 11.5})],
          [(f"statement ids {REAL_NOTE}#n (headers take a number too) · label: AI panel", {"color": SLATE,
                                                                                            "size": 11})]]
    h_ka = sum(cv.rich(xr + pad, 0, wr - 2 * pad, ln, draw=False) + 0.04 for ln in ka)
    h_right = pad + h_ka + 0.12 + sum(lh[t] for t, _ in lines) + pad - 0.05
    # the left column: the raw cell
    kb = [[("BEFORE · THE MTSAMPLES CSV CELL", {"bold": True, "color": TEAL, "size": 11.5})],
          [(f"one line of {len(raw.split()):,} words: headers inline, line breaks flattened into ','",
            {"color": SLATE, "size": 11})]]
    h_kb = sum(cv.rich(xl + pad, 0, wl - 2 * pad, ln, draw=False) + 0.04 for ln in kb)
    mono = cv.prop(11.5, mono=True)
    wrapped = textwrap.fill(before, width=int((wl - 2 * pad) / cv.tw("M", mono)), break_on_hyphens=False,
                            replace_whitespace=False, drop_whitespace=True)
    h_mono = cv.rich(xl + pad, 0, wl - 2 * pad, (wrapped, {"mono": True}), size=11.5, line=1.38, draw=False)
    h_before = pad + h_kb + 0.12 + h_mono + pad
    # ... and what preprocessing does, with the labels of the note
    counts = ", ".join(f"{n} {D.LABEL_NAMES.get(k, k)}" for k, n in lab_count.most_common())
    how = [[("PREPROCESSING", {"bold": True, "color": TEAL, "size": 11.5}),
            (f"  consulttrace.segment, {rn['segmenter']}", {"color": SLATE, "size": 11})]]
    how += [("•", t) for t in (
        "section headers restored from the inline 'HEADER: ,' markers",
        "flattened line breaks (',') and inline numbered lists split",
        "sentences segmented; clinical abbreviations and units kept intact",
        "every statement keeps its section and gets an id")]
    how += [[("LABELS", {"bold": True, "color": TEAL, "size": 11.5})],
            [f"AI panel of {_num_word(len(F.JUDGES))} LLM judges ({PANEL_DEV}): {counts} in the whole note. The "
             f"{plan_sec} section alone mixes {_num_word(len(by_sec[plan_sec]))} labels."]]
    gaps_how = [0.06] + [0.04] * 3 + [0.16, 0.06, 0]
    bullet = 0.2

    def how_line(ln, yy, draw=True) -> float:
        if isinstance(ln, tuple):   # a bullet with a hanging indent
            cv.rich(xl + pad, yy, bullet, (ln[0], {"bold": True, "color": TEAL}), draw=draw)
            return cv.rich(xl + pad + bullet, yy, wl - 2 * pad - bullet, ln[1], draw=draw)
        return cv.rich(xl + pad, yy, wl - 2 * pad, ln, draw=draw)

    hs_how = [how_line(ln, 0, draw=False) for ln in how]
    h_how = pad + sum(hs_how) + sum(gaps_how[:len(how) - 1]) + pad
    total = max(h_right, h_before + gap + h_how)
    h_how = total - h_before - gap
    cv.box(xl, y, wl, h_before, fill=PANEL)
    cv.box(xl, y + h_before + gap, wl, h_how, fill=PANEL_TEAL, edge=BORDER_TEAL)
    cv.box(xr, y, wr, total, fill="#FFFFFF", edge=BORDER)
    cv.arrow(xa, y + h_before / 2 - 0.22, w=0.38, h=0.44)
    yy = y + pad
    for ln in kb:
        yy += cv.rich(xl + pad, yy, wl - 2 * pad, ln) + 0.04
    cv.rich(xl + pad, yy + 0.12, wl - 2 * pad, (wrapped, {"mono": True}), size=11.5, line=1.38)
    yy = y + h_before + gap + pad
    for ln, g in zip(how, gaps_how):
        yy += how_line(ln, yy) + g
    yy = y + pad
    for ln in ka:
        yy += cv.rich(xr + pad, yy, wr - 2 * pad, ln) + 0.04
    yy += 0.12
    xs_id = xr + pad
    xs_chip, wchip = xs_id + 0.55, 1.72
    xs_txt = xs_chip + wchip + 0.14
    wtxt = WIDTH - M - pad - xs_txt
    for t, v in lines:
        if t == "gap":
            cv.rich(xs_id, yy + 0.07, WIDTH - M - pad - xs_id, (v, {"italic": True, "color": SLATE}), size=11.5)
        elif t == "h":
            cv.rich(xs_id, yy + 0.05, WIDTH - M - pad - xs_id, (shown[v].rstrip(":"), {"bold": True, "color": NAVY}),
                    size=12)
        else:
            u = units[v]
            lab = labels[f"{REAL_NOTE}#{u.idx}"]
            cv.label(xs_id, yy + 0.15, f"#{u.idx}", size=11.5, color=SLATE)
            cv.chip(xs_chip, yy + 0.01, wchip, lab["label"], h=0.28, size=11)
            sub = lab.get("subtype") if lab["label"] == "CRITICAL" else None
            cv.rich(xs_txt, yy + 0.05, wtxt, [(shown[v], {"color": DARK})]
                    + ([(f"  · {F.SUBTYPE_NAMES.get(sub, sub)}", {"color": SLATE, "italic": True, "size": 11})]
                       if sub else []), size=12)
        yy += lh[t]
    y += total + 0.2
    cv.footer(y, [[f"{CREDIT}; a real_dev note only, every statement cut to at most {_num_word(MAX_RUN)} words (no span "
                   "of six or more words of the note)."]])
    if found := named_test_notes(cv.strings, rn["splits"]):
        raise SystemExit(f"{FILES['real']}: names real_test note(s) {found}")
    for s in cv.strings:   # nothing drawn may repeat six words of the note (headers, captions and excerpts alike)
        check_excerpt(s, note_text, "a text of the figure")
    return cv


# ----------------------------------------------------------------------------------------------------------- main
BUILDERS = {"synthetic": fig_synthetic, "input_output": fig_input_output, "real": fig_real}


def build(out_dir: Path = OUT, only=None, root: Path = ROOT) -> dict[str, Path | None]:
    out = {}
    for key, fn in BUILDERS.items():
        if only and key not in only:
            continue
        cv = fn(root)
        out[key] = cv.save(Path(out_dir) / FILES[key]) if cv else None
    return out


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--out-dir", default=str(OUT), help="PNG folder (default: visuals/)")
    ap.add_argument("--only", nargs="+", choices=list(BUILDERS), help="build only these figures")
    a = ap.parse_args(argv)
    for key, p in build(Path(a.out_dir), a.only).items():
        print(f"{key}: {p}" if p else f"{key}: skipped (the real_dev MTSamples text {REAL_NOTES} is not available; "
                                      f"the existing {FILES[key]} is kept)")


if __name__ == "__main__":
    main()
