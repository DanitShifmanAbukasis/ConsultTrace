"""Reproduce the reported numbers from the shipped predictions, in a scratch copy, and diff them with the shipped files.

A stranger cannot regenerate the labels or the generations (LLM agents, ~180 GB of local models), but
must be able to re-derive the reported numbers from the saved predictions. In a temporary root this runs
  evaluate (every system that has a metrics file) -> compare (every pair in comparisons_<split>.json) -> sensitivity ->
  calibration -> collect_errors (real_dev and dev, the systems of the shipped error matrices) -> shortcut_test --contrasts-only
and checks:
  * every number of every results/metrics/*.json (relative tolerance 1e-9) and every row of results/metrics/summary.csv;
  * data/real/annotation/label_provenance.jsonl (rebuilt by sensitivity) byte for byte;
  * the dev error lists behind the error analysis (results/error_analysis/errors_<split>.jsonl: model, statement, FN/FP);
  * the per-category counts of error_taxonomy.json, recounted from error_categories_real_dev.csv (the categories themselves
    were assigned by fixed rules plus an LLM agent and are not re-derived);
  * the slide-15 contrasts in shortcut_test_dev.json, recomputed from the saved per-statement scores (re-scoring the edited
    statements needs the models: python -m consulttrace.eval.shortcut_test).
In a public checkout the git-ignored real-note files (MTSamples text) are absent: evaluate, sensitivity and calibration then
read their text-free copies (consulttrace.real.text_free), and every check that needs the text itself (the real-dev error
list and the error-taxonomy counts) is printed as NOT RUN with the file it needs; it is never counted as passed.
Read-only inputs (data/, configs/, reports/, results/predictions/) are linked; the parts a step writes (data/real/annotation/,
results/error_analysis/) are copied, and the run fails if any project file under data/, configs/ or reports/ changes.
CPU only; no model is loaded; the project's results/ are never written.

Usage:  PYTHONPATH=src .venv/bin/python -m consulttrace.eval.reproduce [--keep]
Exit 0 when everything matches; 1 otherwise (the differences are printed).
"""
from __future__ import annotations

import argparse
import collections
import csv
import json
import math
import os
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
GUARDED = ("data", "configs", "reports")  # linked into the scratch root: must not change


def _mirror(src: Path, dst: Path, copy: tuple[str, ...]) -> None:
    """Link the children of src into dst, except the relative paths in `copy` (e.g. "real/annotation"), which are copied so a
    step that writes there stays inside the scratch root."""
    dst.mkdir(parents=True)
    heads = collections.defaultdict(list)
    for c in copy:
        head, _, rest = c.partition("/")
        heads[head].append(rest)
    for p in src.iterdir():
        if p.name not in heads:
            os.symlink(p, dst / p.name)
        elif all(heads[p.name]):
            _mirror(p, dst / p.name, tuple(heads[p.name]))
        elif p.is_dir():
            shutil.copytree(p, dst / p.name)
        else:
            shutil.copy2(p, dst / p.name)


def _snapshot() -> dict:
    return {str(f): (f.stat().st_size, f.stat().st_mtime_ns) for rel in GUARDED for f in (ROOT / rel).rglob("*") if f.is_file()}


def _summary_rows(path: Path) -> dict:
    return {(r["model"], r["split"]): r for r in csv.DictReader(open(path))} if path.exists() else {}


def _cell_equal(a: str, b: str, tol=1e-9) -> bool:
    if a == b:
        return True
    try:
        x, y = float(a), float(b)
    except ValueError:
        return False
    return abs(x - y) <= tol * max(1.0, abs(x), abs(y))


def _error_keys(path: Path) -> collections.Counter:
    return collections.Counter((r["model"], r["statement_id"], r["error"]) for r in map(json.loads, open(path))) if path.exists() \
        else collections.Counter()


def _taxonomy_recount(ea: Path) -> list[str]:
    """Per-category, per-system counts of error_taxonomy.json vs a recount of error_categories_real_dev.csv."""
    tax = json.loads((ea / "error_taxonomy.json").read_text())
    rows = list(csv.DictReader(open(ea / "error_categories_real_dev.csv")))
    cnt = collections.Counter((r["category"], r["model"]) for r in rows)
    out = []
    for cat in tax.get("categories", []):
        for m, n in (cat.get("count") or {}).items():
            if isinstance(n, int) and cnt.get((cat["name"], m), 0) != n:
                out.append(f"{cat['name']} / {m}: taxonomy {n} vs recount {cnt.get((cat['name'], m), 0)}")
    return out


def _numbers_equal(a, b, path="", out=None, tol=1e-9):
    out = [] if out is None else out
    if isinstance(a, dict) and isinstance(b, dict):
        for k in sorted(set(a) | set(b)):
            if k not in a or k not in b:
                out.append(f"{path}/{k}: only in {'original' if k in a else 'reproduced'}")
            else:
                _numbers_equal(a[k], b[k], f"{path}/{k}", out, tol)
    elif isinstance(a, list) and isinstance(b, list):
        if len(a) != len(b):
            out.append(f"{path}: list length {len(a)} vs {len(b)}")
        for i, (x, y) in enumerate(zip(a, b)):
            _numbers_equal(x, y, f"{path}[{i}]", out, tol)
    elif isinstance(a, (int, float)) and isinstance(b, (int, float)) and not isinstance(a, bool):
        if not (a == b or (math.isfinite(a) and math.isfinite(b) and abs(a - b) <= tol * max(1.0, abs(a), abs(b)))):
            out.append(f"{path}: {a} vs {b}")
    elif a != b:
        out.append(f"{path}: {str(a)[:60]!r} vs {str(b)[:60]!r}")
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--keep", action="store_true", help="keep the scratch root (printed) for inspection")
    a = ap.parse_args()
    metrics = ROOT / "results" / "metrics"
    ea = ROOT / "results" / "error_analysis"
    models = sorted(p.stem for p in metrics.glob("*.json")
                    if not p.stem.startswith(("comparisons_", "sensitivity_", "calibration_")))
    before = _snapshot()
    tmp = Path(tempfile.mkdtemp(prefix="consulttrace_repro_"))
    bad = 0
    not_run: list[str] = []

    def skip(what: str) -> None:
        not_run.append(what)
        print(f"NOT RUN  {what}", flush=True)
    try:
        shutil.copytree(ROOT / "src", tmp / "src")
        _mirror(ROOT / "data", tmp / "data", ("real/annotation",))
        for rel in ("configs", "reports"):
            os.symlink(ROOT / rel, tmp / rel)
        (tmp / "results").mkdir()
        os.symlink(ROOT / "results" / "predictions", tmp / "results" / "predictions")
        (tmp / "results" / "metrics").mkdir()
        shutil.copytree(ea, tmp / "results" / "error_analysis")
        env = dict(os.environ, PYTHONPATH=str(tmp / "src"))
        py = [sys.executable, "-m"]

        def run(*args) -> str:
            r = subprocess.run(py + list(args), cwd=tmp, env=env, capture_output=True, text=True)
            if r.returncode != 0:
                print(r.stdout[-2000:], r.stderr[-2000:])
                raise SystemExit(f"failed: {' '.join(args)}")
            return r.stdout
        print(f"[1/6] evaluate {len(models)} systems", flush=True)
        run("consulttrace.eval.evaluate", "--models", *models)
        for f in sorted(metrics.glob("comparisons_*.json")):
            split = f.stem[len("comparisons_"):]
            pairs = sorted(json.loads(f.read_text()))
            print(f"[2/6] compare {split}: {len(pairs)} pairs", flush=True)
            run("consulttrace.eval.compare", "--split", split, "--pairs", *pairs)
        print("[3/6] sensitivity", flush=True)
        run("consulttrace.eval.sensitivity")
        print("[4/6] calibration", flush=True)
        run("consulttrace.eval.calibration")
        print("[5/6] collect_errors (dev splits)", flush=True)
        for split in ("real_dev", "dev"):
            mx = ea / f"errors_{split}_matrix.csv"
            if mx.exists():
                run("consulttrace.eval.collect_errors", "--split", split, "--models", *next(csv.reader(open(mx)))[5:])
            else:
                skip(f"collect_errors --split {split}: needs results/error_analysis/{mx.name} (git-ignored, MTSamples text)")
        print("[6/6] shortcut-test contrasts (saved scores)", flush=True)
        sc_path = ea / "shortcut_test_dev.json"
        sc_new = json.loads(run("consulttrace.eval.shortcut_test", "--contrasts-only")) if sc_path.exists() else None

        def report(name: str, diffs: list[str]) -> None:
            nonlocal bad
            if diffs:
                bad += 1
                print(f"DIFFERS  {name}: {len(diffs)} values, e.g. " + "; ".join(diffs[:3]))
            else:
                print(f"same     {name}")
        for f in sorted(metrics.glob("*.json")):
            g = tmp / "results" / "metrics" / f.name
            if not g.exists():
                print(f"MISSING  {f.name} (not re-derived)")
                bad += 1
                continue
            report(f.name, _numbers_equal(json.loads(f.read_text()), json.loads(g.read_text())))
        old, new = _summary_rows(metrics / "summary.csv"), _summary_rows(tmp / "results" / "metrics" / "summary.csv")
        report("summary.csv", [f"{k}: only in {'original' if k in old else 'reproduced'}" for k in set(old) ^ set(new)]
               + [f"{k}/{c}: {old[k][c]} vs {new[k].get(c)}" for k in set(old) & set(new) for c in old[k]
                  if not _cell_equal(old[k][c], new[k].get(c, ""))])
        lp, lp_new = ROOT / "data/real/annotation/label_provenance.jsonl", tmp / "data/real/annotation/label_provenance.jsonl"
        if lp.exists():
            report("data/real/annotation/label_provenance.jsonl",
                   [] if lp.read_bytes() == lp_new.read_bytes() else ["file content differs"])
        for split in ("real_dev", "dev"):
            f = ea / f"errors_{split}.jsonl"
            if f.exists():
                o, n = _error_keys(f), _error_keys(tmp / "results" / "error_analysis" / f.name)
                report(f"error_analysis/{f.name}", [f"{k}: {o[k]} vs {n[k]}" for k in set(o) | set(n) if o[k] != n[k]])
            else:
                skip(f"error_analysis/{f.name}: git-ignored (MTSamples text)")
        if (ea / "error_taxonomy.json").exists() and (ea / "error_categories_real_dev.csv").exists():
            report("error_analysis/error_taxonomy.json (category counts)", _taxonomy_recount(ea))
        else:
            skip("error_analysis/error_taxonomy.json (category counts): needs error_taxonomy.json and "
                 "error_categories_real_dev.csv (git-ignored; public version: error_taxonomy_public.json)")
        if sc_new is not None:
            report("error_analysis/shortcut_test_dev.json (contrasts)",
                   _numbers_equal(json.loads(sc_path.read_text()).get("contrasts"), sc_new))
    finally:
        changed = [k for k, v in _snapshot().items() if before.get(k) != v] + [k for k in before if not Path(k).exists()]
        if changed:
            print(f"PROJECT FILES CHANGED during the run ({len(changed)}), e.g. " + "; ".join(changed[:3]))
        if a.keep:
            print(f"scratch root kept: {tmp}")
        else:
            shutil.rmtree(tmp, ignore_errors=True)
    bad += bool(changed)
    if bad:
        print(f"{bad} check(s) failed")
    elif not_run:
        print(f"ALL RECOMPUTED NUMBERS REPRODUCED; {len(not_run)} text-dependent check(s) NOT RUN (git-ignored MTSamples "
              "files absent; README §7)")
    else:
        print("ALL REPORTED NUMBERS REPRODUCED")
    raise SystemExit(1 if bad else 0)


if __name__ == "__main__":
    main()
