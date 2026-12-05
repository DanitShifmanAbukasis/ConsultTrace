"""Single entry point: recompute the whole EDA from files.

    PYTHONPATH=src .venv/bin/python -m consulttrace.eda.run_all [--no-embeddings] [--syn-dir D] [--pred-dir D] [--out-dir D] [--threads 4]

Writes reports/eda/{EDA_report.html, eda_stats.json, README.md, figures/*.png, tables/*.csv}; caches embeddings in
reports/eda/cache/. Never writes to data/ (validation is recomputed in memory).
"""
from __future__ import annotations

import os
import sys

_THREADS = "4"
for _a, _b in zip(sys.argv, sys.argv[1:]):
    if _a == "--threads":
        _THREADS = _b
for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "VECLIB_MAXIMUM_THREADS", "NUMEXPR_NUM_THREADS", "NUMBA_NUM_THREADS"):
    os.environ.setdefault(_v, _THREADS)
os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
os.environ.setdefault("PYTORCH_ENABLE_MPS_FALLBACK", "0")   # CPU only: the GPU belongs to the team's experiments

import argparse  # noqa: E402
import json  # noqa: E402
import time  # noqa: E402
import warnings  # noqa: E402
from pathlib import Path  # noqa: E402

from consulttrace.eda import (bias, context, coverage, data, difficulty, examples, label_quality, leakage, realism, report,  # noqa: E402
                              sanity, slides, variability)
from consulttrace.eda.style import FigureRegistry  # noqa: E402
from consulttrace.eda.util import jsonable, missing_deck_keys  # noqa: E402

OBJECTIVES = [sanity, coverage, realism, variability, label_quality, leakage, bias, difficulty]


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="ConsultTrace EDA: recompute every statistic, figure and the HTML report from files.")
    ap.add_argument("--syn-dir", default=None, help="synthetic data directory (default data/synthetic/v1)")
    ap.add_argument("--pred-dir", default=None, help="model predictions directory (default results/predictions)")
    ap.add_argument("--processed-dir", default=None, help="processed statement files (default data/processed)")
    ap.add_argument("--out-dir", default=None, help="output directory (default reports/eda)")
    ap.add_argument("--no-embeddings", action="store_true", help="skip sentence embeddings (UMAP, embedding similarity)")
    ap.add_argument("--threads", type=int, default=4, help="CPU threads for embeddings / BLAS (default 4)")
    a = ap.parse_args(argv)
    warnings.filterwarnings("ignore")
    paths = data.Paths()
    if a.syn_dir:
        paths.syn_dir = Path(a.syn_dir).resolve()
    if a.pred_dir:
        paths.pred_dir = Path(a.pred_dir).resolve()
    if a.processed_dir:
        paths.processed_dir = Path(a.processed_dir).resolve()
    if a.out_dir:
        paths.out_dir = Path(a.out_dir).resolve()
    paths.fig_dir.mkdir(parents=True, exist_ok=True)
    for p in paths.fig_dir.glob("*.png"):
        p.unlink()
    t0 = time.time()

    def log(msg: str) -> None:
        print(f"[{time.time() - t0:6.1f}s] {msg}", flush=True)

    d = data.load(paths)
    log(f"loaded: {len(d.scen):,} scenarios, {len(d.raw):,} raw generations, {len(d.notes):,} generated notes "
        f"({int(d.notes['kept'].sum()):,} kept), {len(d.syn_st):,} synthetic + {len(d.real_st):,} real statements")
    reg = FigureRegistry(paths.fig_dir)
    ctx = context.build(d, reg, use_embeddings=not a.no_embeddings, threads=a.threads)
    log(f"context built (embeddings {'on' if ctx.note_vecs else 'off'}; newly embedded chunks: {getattr(ctx.embedder, 'n_computed', 0)})")
    sections = []
    for mod in OBJECTIVES:
        sections.append(mod.run(ctx))
        log(f"objective {sections[-1].number} {sections[-1].title}: {len(sections[-1].figures)} figure(s)")
    slide_recs = slides.run(ctx, paths.fig_dir / "slides")
    log(f"slide figures: {len(slide_recs)} written to {paths.fig_dir / 'slides'}")
    ex = examples.build(ctx)
    card = report.dataset_card(ctx)
    stats = {"generated_at": d.provenance["loaded_at"], "snapshot": {
        "planned_notes": len(d.scen), "generated_notes": len(d.notes), "kept_notes": int(d.notes["kept"].sum()),
        "splits_with_kept_notes": d.splits_present(), "audit_available": d.audit is not None, "final_notes_available": d.final is not None,
        "train_available": ctx.flags["train_available"], "real_label_set": d.real_label_set, "embeddings": bool(ctx.note_vecs)},
        "splits": report.splits_table(ctx).to_dict(orient="records"), "dataset_card": card.to_dict(orient="records"),
        **{k: v for k, v in ctx.stats.items()}, "examples": ex["picked"], "figures": reg.items, "slides": slide_recs,
        "provenance": d.provenance}
    stats["key_findings"] = report.key_findings(ctx)
    stats["deck_keys_missing"] = missing_deck_keys(jsonable(stats), embeddings=bool(ctx.note_vecs))
    for k in stats["deck_keys_missing"]:
        print(f"WARNING eda_stats.json: key read by the deck is missing: {k}", file=sys.stderr)
    paths.out_dir.mkdir(parents=True, exist_ok=True)
    (paths.out_dir / "eda_stats.json").write_text(json.dumps(jsonable(stats), indent=1, ensure_ascii=False), encoding="utf-8")
    html = report.render(ctx, sections, ex, card, stats)
    (paths.out_dir / "EDA_report.html").write_text(html, encoding="utf-8")
    (paths.out_dir / "README.md").write_text(report.readme(ctx, reg.items, stats, slide_recs), encoding="utf-8")
    log(f"wrote {paths.out_dir / 'EDA_report.html'} ({len(html) / 1e6:.1f} MB), eda_stats.json, README.md, {len(reg.items)} figures")
    for k in stats["key_findings"]:
        print(" -", k.replace("<b>", "").replace("</b>", ""))
    return 0


if __name__ == "__main__":
    sys.exit(main())
