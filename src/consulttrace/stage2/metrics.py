"""Stage-2 scoring: omission recall, precision, F1/F2 and false alarms per letter, with note-level bootstrap CIs.

Per letter and detector, given the recommendation units and the detector's flags (True = OMITTED):
  * an OMITTED gold item is *caught* if a flagged unit carries it. Oracle: its own unit. End-to-end: the item must also
    have been predicted CRITICAL by Stage 1 (otherwise no unit carries it and the omission is missed);
  * TP = caught OMITTED items, FN = OMITTED items not caught (recall is always over all gold OMITTED pairs, so oracle
    and end-to-end recall share a denominator);
  * every other flag is a false alarm (FP): a flag on a PRESERVED item, or (end-to-end only) on a statement Stage 1
    predicted CRITICAL that is not gold critical.
The bootstrap resamples notes (both letters of a note move together); the same seed gives the same resamples for every
detector on the same notes, so intervals of different detectors are paired.
"""
from __future__ import annotations

import collections

import numpy as np

from consulttrace.stage2.data import Letter, Unit

COUNT_KEYS = ("tp", "fp", "fn", "fp_preserved", "fp_stage1", "n_letters", "n_complete", "n_omission_letters",
              "fp_complete", "fp_omission", "n_omitted", "n_omitted_covered", "n_units", "n_flags", "n_preserved_units",
              "n_stage1_fp_units", "omission_letters_all_caught", "complete_letters_no_flag", "n_unanswered")
STAT_KEYS = ("recall", "precision", "f1", "f2", "fa_per_letter", "fa_per_complete_letter", "fa_per_omission_letter",
             "fa_rate_preserved_units", "stage1_coverage", "recall_given_stage1", "omission_letters_all_caught_rate",
             "complete_letters_no_flag_rate")
CI_KEYS = ("recall", "precision", "f1", "f2", "fa_per_letter", "fa_per_complete_letter")


def prf(tp: int, fp: int, fn: int, beta: float = 2.0) -> dict:
    p = tp / (tp + fp) if tp + fp else 0.0
    r = tp / (tp + fn) if tp + fn else 0.0
    f1 = 2 * p * r / (p + r) if p + r else 0.0
    f2 = 5 * p * r / (4 * p + r) if 4 * p + r else 0.0
    b2 = beta * beta
    fb = (1 + b2) * p * r / (b2 * p + r) if b2 * p + r else 0.0
    return {"precision": p, "recall": r, "f1": f1, "f2": f2, "fbeta": fb}


def score_letter(letter: Letter, units: list[Unit], flags: list[bool], unanswered: int = 0) -> dict:
    if len(units) != len(flags):
        raise ValueError(f"{letter.letter_id}: {len(units)} units but {len(flags)} decisions")
    omitted = letter.omitted
    caught: set[str] = set()
    covered: set[str] = set()
    fp = fp_pres = fp_s1 = 0
    for u, f in zip(units, flags):
        covered |= set(u.items)
        if not f:
            continue
        hit = set(u.items) & omitted
        if hit:
            caught |= hit
        else:
            fp += 1
            if u.items:
                fp_pres += 1
            else:
                fp_s1 += 1
    complete = letter.variant == "complete"
    return {
        "letter_id": letter.letter_id, "note_id": letter.note_id, "split": letter.split, "variant": letter.variant,
        "tp": len(caught), "fn": len(omitted - caught), "fp": fp, "fp_preserved": fp_pres, "fp_stage1": fp_s1,
        "n_letters": 1, "n_complete": int(complete), "n_omission_letters": int(not complete),
        "fp_complete": fp if complete else 0, "fp_omission": 0 if complete else fp,
        "n_omitted": len(omitted), "n_omitted_covered": len(omitted & covered),
        "n_units": len(units), "n_flags": int(sum(bool(f) for f in flags)),
        "n_preserved_units": sum(1 for u in units if u.items and not set(u.items) & omitted),
        "n_stage1_fp_units": sum(1 for u in units if not u.items),
        "omission_letters_all_caught": int(not complete and omitted <= caught),
        "complete_letters_no_flag": int(complete and not any(flags)),
        "n_unanswered": int(unanswered),
        "caught": sorted(caught), "missed": sorted(omitted - caught),
    }


def _div(a, b):
    a = np.asarray(a, dtype=float)
    b = np.asarray(b, dtype=float)
    with np.errstate(divide="ignore", invalid="ignore"):
        return np.where(b > 0, a / np.where(b > 0, b, 1.0), np.nan)


def _stats(S: dict) -> dict:
    """Ratios from summed counts (scalars or arrays of bootstrap sums). Precision is 0 when nothing is flagged."""
    tp, fp, fn = (np.asarray(S[k], dtype=float) for k in ("tp", "fp", "fn"))
    p = np.where(tp + fp > 0, _div(tp, tp + fp), 0.0)
    r = _div(tp, tp + fn)
    with np.errstate(divide="ignore", invalid="ignore"):
        f1 = np.where(p + r > 0, 2 * p * r / np.where(p + r > 0, p + r, 1.0), 0.0)
        f2 = np.where(4 * p + r > 0, 5 * p * r / np.where(4 * p + r > 0, 4 * p + r, 1.0), 0.0)
    f1 = np.where(np.isnan(r), np.nan, f1)
    f2 = np.where(np.isnan(r), np.nan, f2)
    return {
        "recall": r, "precision": p, "f1": f1, "f2": f2,
        "fa_per_letter": _div(fp, S["n_letters"]),
        "fa_per_complete_letter": _div(S["fp_complete"], S["n_complete"]),
        "fa_per_omission_letter": _div(S["fp_omission"], S["n_omission_letters"]),
        "fa_rate_preserved_units": _div(S["fp_preserved"], S["n_preserved_units"]),
        "stage1_coverage": _div(S["n_omitted_covered"], S["n_omitted"]),
        "recall_given_stage1": _div(tp, S["n_omitted_covered"]),
        "omission_letters_all_caught_rate": _div(S["omission_letters_all_caught"], S["n_omission_letters"]),
        "complete_letters_no_flag_rate": _div(S["complete_letters_no_flag"], S["n_complete"]),
    }


def _clean(v):
    v = float(v)
    return None if np.isnan(v) else v


def _note_matrix(rows: list[dict], notes: list[str]) -> np.ndarray:
    agg = collections.defaultdict(lambda: np.zeros(len(COUNT_KEYS)))
    for r in rows:
        agg[r["note_id"]] += np.array([r[k] for k in COUNT_KEYS], dtype=float)
    return np.stack([agg[n] for n in notes])


def _boot_stats(M: np.ndarray, idx: np.ndarray) -> dict:
    S = M[idx].sum(axis=1)
    return _stats({k: S[:, j] for j, k in enumerate(COUNT_KEYS)})


def summarize(rows: list[dict], n_boot: int = 2000, seed: int = 0) -> dict:
    """Totals, ratios and (n_boot > 0, >1 note) note-level percentile bootstrap 95% CIs of CI_KEYS."""
    if not rows:
        return {"n_letters": 0}
    tot = {k: int(sum(r[k] for r in rows)) for k in COUNT_KEYS}
    out = dict(tot)
    out.update({k: _clean(v) for k, v in _stats(tot).items()})
    notes = sorted({r["note_id"] for r in rows})
    out["n_notes"] = len(notes)
    if n_boot and len(notes) > 1:
        M = _note_matrix(rows, notes)
        idx = np.random.default_rng(seed).integers(0, len(notes), size=(n_boot, len(notes)))
        st = _boot_stats(M, idx)
        out["ci95"] = {k: [_clean(np.nanpercentile(st[k], 2.5)), _clean(np.nanpercentile(st[k], 97.5))]
                       if np.isfinite(st[k]).any() else [None, None] for k in CI_KEYS}
        out["bootstrap"] = {"n": n_boot, "seed": seed, "unit": "note", "n_notes": len(notes)}
    return out


def paired_delta(rows_a: list[dict], rows_b: list[dict], stat: str, n_boot: int = 2000, seed: int = 0) -> dict:
    """A - B on the same notes (note-level paired bootstrap, percentile 95% CI)."""
    na, nb = sorted({r["note_id"] for r in rows_a}), sorted({r["note_id"] for r in rows_b})
    if na != nb:
        raise ValueError("paired comparison needs the same notes in both arms")
    ta = _stats({k: sum(r[k] for r in rows_a) for k in COUNT_KEYS})[stat]
    tb = _stats({k: sum(r[k] for r in rows_b) for k in COUNT_KEYS})[stat]
    idx = np.random.default_rng(seed).integers(0, len(na), size=(n_boot, len(na)))
    d = _boot_stats(_note_matrix(rows_a, na), idx)[stat] - _boot_stats(_note_matrix(rows_b, nb), idx)[stat]
    return {"stat": stat, "value_a": _clean(ta), "value_b": _clean(tb), "delta": _clean(ta - tb),
            "ci95": [_clean(np.nanpercentile(d, 2.5)), _clean(np.nanpercentile(d, 97.5))], "n_notes": len(na),
            "n_boot": n_boot, "seed": seed}
