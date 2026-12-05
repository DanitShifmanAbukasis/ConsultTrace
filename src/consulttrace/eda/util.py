"""Small helpers shared by the EDA modules (formatting, intervals, HTML tables, JSON conversion)."""
from __future__ import annotations

import html
import math
from dataclasses import dataclass, field

import numpy as np
import pandas as pd


def is_num(x) -> bool:
    return isinstance(x, (int, float, np.integer, np.floating)) and not (isinstance(x, float) and math.isnan(x))


def pct(x, digits: int = 1) -> str:
    if x is None or (isinstance(x, float) and math.isnan(x)):
        return "n/a"
    return f"{100 * float(x):.{digits}f}%"


def num(x, digits: int = 0) -> str:
    if x is None or (isinstance(x, float) and math.isnan(x)):
        return "n/a"
    if digits == 0:
        return f"{int(round(float(x))):,}"
    return f"{float(x):,.{digits}f}"


def ratio(a, b) -> float:
    return float(a) / float(b) if b else float("nan")


def wilson(k: int, n: int, z: float = 1.96) -> tuple[float, float]:
    if n == 0:
        return float("nan"), float("nan")
    p = k / n
    den = 1 + z * z / n
    c = (p + z * z / (2 * n)) / den
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / den
    return max(0.0, c - h), min(1.0, c + h)


def describe(s) -> dict:
    s = pd.Series(s, dtype=float).dropna()
    if s.empty:
        return {"n": 0}
    return {"n": int(s.size), "mean": float(s.mean()), "median": float(s.median()), "q1": float(s.quantile(0.25)),
            "q3": float(s.quantile(0.75)), "min": float(s.min()), "max": float(s.max()), "sd": float(s.std(ddof=0))}


def jsonable(o):
    if isinstance(o, dict):
        return {str(k): jsonable(v) for k, v in o.items()}
    if isinstance(o, (list, tuple, set)):
        return [jsonable(v) for v in o]
    if isinstance(o, (np.integer,)):
        return int(o)
    if isinstance(o, (np.floating, float)):
        f = float(o)
        return None if math.isnan(f) or math.isinf(f) else round(f, 6)
    if isinstance(o, np.bool_):
        return bool(o)
    if isinstance(o, np.ndarray):
        return jsonable(o.tolist())
    if isinstance(o, pd.DataFrame):
        return jsonable(o.to_dict(orient="records"))
    if isinstance(o, pd.Series):
        return jsonable(o.to_dict())
    return o


def esc(s) -> str:
    return html.escape(str(s), quote=True)


def html_table(df: pd.DataFrame, *, caption: str | None = None, fmt: dict | None = None, raw_cols: set | None = None,
               cls: str = "tbl", max_rows: int | None = None) -> str:
    """Render a DataFrame as a compact HTML table. `fmt` maps column -> callable; `raw_cols` are inserted unescaped."""
    fmt = fmt or {}
    raw_cols = raw_cols or set()
    d = df if max_rows is None else df.head(max_rows)
    out = [f'<table class="{cls}">']
    if caption:
        out.append(f"<caption>{esc(caption)}</caption>")
    out.append("<thead><tr>" + "".join(f"<th>{esc(c)}</th>" for c in d.columns) + "</tr></thead><tbody>")
    for _, row in d.iterrows():
        cells = []
        for c in d.columns:
            v = row[c]
            if c in fmt:
                v = fmt[c](v)
            elif isinstance(v, float):
                v = "" if math.isnan(v) else (f"{v:,.3f}" if abs(v) < 1 else f"{v:,.1f}")
            elif isinstance(v, (int, np.integer)):
                v = f"{int(v):,}"
            cells.append(f"<td>{v if c in raw_cols else esc(v)}</td>")
        out.append("<tr>" + "".join(cells) + "</tr>")
    out.append("</tbody></table>")
    return "".join(out)


@dataclass
class Section:
    """One EDA objective as rendered in the report: checked -> results -> figures -> interpretation -> decisions."""
    key: str
    number: int
    title: str
    question: str
    checked: list = field(default_factory=list)
    results: list = field(default_factory=list)
    figures: list = field(default_factory=list)
    tables: list = field(default_factory=list)
    interpretation: list = field(default_factory=list)
    learned: list = field(default_factory=list)
    changed: list = field(default_factory=list)
    notes: list = field(default_factory=list)


STAGE_KEYS = ("split", "generator", "planned", "generated", "parsed", "passed checks", "audited", "kept")


def missing_deck_keys(stats: dict, embeddings: bool = True) -> list[str]:
    """eda_stats.json keys read by the midterm deck (src/consulttrace/report/*) that are missing or empty."""
    miss = []

    def get(path: list):
        cur = stats
        for k in path:
            if not isinstance(cur, dict) or k not in cur:
                miss.append(".".join(map(str, path)))
                return None
            cur = cur[k]
        if cur is None:
            miss.append(".".join(map(str, path)) + " (null)")
        return cur

    sc = get(["sanity", "stage_counts"])
    if isinstance(sc, list) and (not sc or any(set(STAGE_KEYS) - set(r) for r in sc)):
        miss.append("sanity.stage_counts[*] fields " + ", ".join(STAGE_KEYS))
    for k in ("synthetic", "real", "real_dev"):
        get(["bias_balance", "inpatient_plan_per_critical", k])
    get(["bias_balance", "class_balance", "synthetic", "overall", "share"])
    get(["bias_balance", "class_balance", "real", "real_dev", "share"])
    for src in ("synthetic", "real_dev", "real"):
        for k in ("post_discharge_cue_share_of_critical", "inpatient_cue_share_of_inpatient_plan"):
            get(["leakage", "cue_words", src, k])
    get(["leakage", "cue_words", "synthetic", "inpatient_cue_detected_when_not_planned"])
    get(["leakage", "split_overlaps", "archetype_overlaps"])
    get(["leakage", "split_overlaps", "kb_content_overlap_with_train", "dev", "share"])
    sh = get(["leakage", "shared_statements"])
    if isinstance(sh, dict) and (not sh or any("exact_critical_n" not in v for v in sh.values())):
        miss.append("leakage.shared_statements.<pair>.exact_critical_n")
    for es in ("synthetic dev", "real dev"):
        get(["leakage", "shortcut_probes", "results", "section only", es, "auc"])
    for g in ("real (80 annotated)", "synthetic"):
        get(["realism", "length", g, "median"])
    get(["realism", "c2st", "note_tfidf_vs_real80", "auc"])
    if embeddings:
        get(["realism", "embedding", "neighbour_purity", "real"])
    kn = get(["label_quality", "items", "kept_notes"])
    if isinstance(kn, dict) and (not kn or any("match" not in v or "facts_kept_item_share" not in v for v in kn.values())):
        miss.append("label_quality.items.kept_notes.<gen>.match / facts_kept_item_share")
    get(["label_quality", "real_agreement"])
    sl = (stats.get("difficulty") or {}).get("slices") or []
    if not any(x.get("split") == "real_dev" and x.get("family") == "distractor type" and x.get("slice") == "INPATIENT PLAN"
               and str(x.get("model", "")).startswith("rule") for x in sl):
        miss.append("difficulty.slices[real_dev, distractor type, INPATIENT PLAN, model rule*]")
    return miss
