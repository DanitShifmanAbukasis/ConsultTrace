"""Test lock: the single gate for every metric computed on the real_test split (final milestone; test-set firewall, D30).

Rule. A metric on real_test may be computed only if
  (a) the label set is `silver` and every prediction file read (results/predictions/<system>/real_test.jsonl) is listed in
      results/midterm_test_manifest.json with an unchanged SHA-256: a verification read of the MIDTERM systems (the midterm
      evaluate / compare, `python -m consulttrace.eval.reproduce`); or
  (b) the label set is a final reference label set (`panel`, `panel_r0maj`), the systems-freeze manifest
      results/final_freeze_manifest.json exists and none of the prediction files it records changed since, and the test-label
      manifest data/real/labels/real80_panel.manifest.json exists, matches data/real/labels/real80_panel.jsonl (SHA-256 and
      number of statements; any other file it lists, e.g. the r0maj variant, too) and was written after the systems freeze.
Anything else raises SystemExit with the reason. Every allowed evaluation appends one line to logs/test_label_reads.jsonl:
  {"time_ist": ISO time in Israel time, "tool", "models", "label_set", "purpose"}.

Manifests used here:
  results/midterm_test_manifest.json       {"created", "algorithm": "sha256", "n_files", "files": {relative path: sha256}}
                                           (written once, before any final-phase prediction existed; --write-midterm-manifest)
  results/final_freeze_manifest.json       written by consulttrace.real.systems_freeze (created_at, systems[].prediction_files)
  data/real/labels/real80_panel.manifest.json  {"created", "sha256" (of real80_panel.jsonl), "n_statements"[, "files":
                                           {file name in data/real/labels/: sha256}]}, written when the test panel labels are frozen

Scratch copies: consulttrace.eval.reproduce evaluates in a temporary root whose results/predictions is a symlink to the
project's. The manifests are then looked up in the project that symlink points into, and the read is logged in that
project's logs/ (marked as made from a scratch copy), so the verification read is recorded as well.

Usage:
  PYTHONPATH=src .venv/bin/python -m consulttrace.eval.test_lock --status --labels silver --models bioclinicalbert@realdev
  PYTHONPATH=src .venv/bin/python -m consulttrace.eval.test_lock --write-midterm-manifest   # once; refuses to overwrite
No metric is computed and no prediction or label content is printed by this module.
"""
from __future__ import annotations

import argparse
import hashlib
import json
from datetime import datetime
from pathlib import Path
from zoneinfo import ZoneInfo

ROOT = Path(__file__).resolve().parents[3]
TEST_SPLIT = "real_test"
MIDTERM_MANIFEST = Path("results/midterm_test_manifest.json")
FREEZE_MANIFEST = Path("results/final_freeze_manifest.json")
LABEL_DIR = Path("data/real/labels")
PANEL_LABELS = LABEL_DIR / "real80_panel.jsonl"
PANEL_MANIFEST = LABEL_DIR / "real80_panel.manifest.json"
READ_LOG = Path("logs/test_label_reads.jsonl")
MIDTERM_LABEL_SETS = ("silver",)
FINAL_LABEL_SETS = ("panel", "panel_r0maj")
IST = ZoneInfo("Asia/Jerusalem")


def now_ist() -> str:
    return datetime.now(IST).isoformat(timespec="seconds")


def sha256_file(path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def anchor_root(root=None) -> Path:
    """The project whose manifests and read log apply: `root` itself or, in a scratch copy whose results/predictions is a
    symlink (eval.reproduce), the project that symlink points into."""
    root = Path(root or ROOT)
    pred = root / "results" / "predictions"
    if pred.is_symlink():
        target = pred.resolve()
        if target.name == "predictions" and target.parent.name == "results":
            return target.parent.parent
    return root


def _find(root: Path, rel: Path) -> Path:
    p = root / rel
    return p if p.exists() else anchor_root(root) / rel


def prediction_file(model: str, root=None, split: str = TEST_SPLIT) -> Path:
    return Path(root or ROOT) / "results" / "predictions" / model / f"{split}.jsonl"


def _time(s) -> datetime | None:
    try:
        t = datetime.fromisoformat(str(s).replace("Z", "+00:00"))
    except (TypeError, ValueError):
        return None
    return t if t.tzinfo else t.replace(tzinfo=IST)


def _count_rows(path: Path) -> int:
    with open(path, encoding="utf-8") as fh:
        return sum(1 for line in fh if line.strip())


def _check_midterm(models, root: Path) -> dict[str, tuple[bool, str]]:
    man_p = _find(root, MIDTERM_MANIFEST)
    if not man_p.exists():
        return {m: (False, f"{MIDTERM_MANIFEST} is missing") for m in models}
    files = json.loads(man_p.read_text(encoding="utf-8")).get("files", {})
    out = {}
    for m in models:
        rel = f"results/predictions/{m}/{TEST_SPLIT}.jsonl"
        f = root / rel
        if not f.exists():
            out[m] = (True, "no real_test prediction file (nothing is read)")
        elif rel not in files:
            out[m] = (False, f"{m} is not a midterm system (its real_test.jsonl is not in {MIDTERM_MANIFEST})")
        elif sha256_file(f) != files[rel]:
            out[m] = (False, f"{m}/real_test.jsonl changed after {MIDTERM_MANIFEST} was written")
        else:
            out[m] = (True, f"midterm verification: {m}/real_test.jsonl matches {MIDTERM_MANIFEST}")
    return out


def check_final_conditions(root=None) -> tuple[bool, str]:
    """Condition (b) without the label-set part: systems frozen (manifest present, frozen predictions unchanged) and the test
    panel labels frozen after them (manifest present and matching)."""
    root = Path(root or ROOT)
    fz_p = _find(root, FREEZE_MANIFEST)
    if not fz_p.exists():
        return False, (f"{FREEZE_MANIFEST} is missing: real_test labels may be used only after every final system is frozen "
                       "(python -m consulttrace.real.systems_freeze)")
    fz = json.loads(fz_p.read_text(encoding="utf-8"))
    changed = [rel for s in fz.get("systems", []) for rel, digest in s.get("prediction_files", {}).items()
               if not _find(root, Path(rel)).exists() or sha256_file(_find(root, Path(rel))) != digest]
    if changed:
        return False, f"{len(changed)} frozen prediction file(s) changed after the systems freeze, e.g. {changed[:3]}"
    pm_p = _find(root, PANEL_MANIFEST)
    if not pm_p.exists():
        return False, (f"{PANEL_MANIFEST} is missing: the real_test panel labels are not frozen yet (written when "
                       f"{PANEL_LABELS.name} is frozen, after the systems freeze)")
    pm = json.loads(pm_p.read_text(encoding="utf-8"))
    lab_p = _find(root, PANEL_LABELS)
    if not lab_p.exists():
        return False, f"{PANEL_LABELS} is missing"
    if pm.get("sha256") != sha256_file(lab_p):
        return False, f"{PANEL_LABELS} does not match the SHA-256 in {PANEL_MANIFEST} (changed after it was frozen?)"
    if pm.get("n_statements") is not None and int(pm["n_statements"]) != _count_rows(lab_p):
        return False, f"{PANEL_LABELS} has {_count_rows(lab_p)} rows, {PANEL_MANIFEST} records {pm['n_statements']}"
    for name, digest in (pm.get("files") or {}).items():
        f = _find(root, LABEL_DIR / Path(name).name)
        if not f.exists() or sha256_file(f) != digest:
            return False, f"{LABEL_DIR / Path(name).name} does not match {PANEL_MANIFEST}"
    t_fz, t_pm = _time(fz.get("created_at") or fz.get("created")), _time(pm.get("created") or pm.get("created_at"))
    if t_fz and t_pm and t_pm < t_fz:
        return False, (f"{PANEL_MANIFEST} ({pm.get('created')}) predates the systems freeze ({fz.get('created_at')}): the test "
                       "labels must be frozen after the systems")
    return True, (f"systems frozen ({FREEZE_MANIFEST}, {fz.get('created_at')}) and real_test panel labels frozen "
                  f"({PANEL_MANIFEST}, {pm.get('created')})")


def check_each(models, label_set: str, root=None) -> dict[str, tuple[bool, str]]:
    """{model: (allowed, reason)} for computing real_test metrics of each model with `label_set`."""
    root = Path(root or ROOT)
    models = list(dict.fromkeys(models))
    if label_set in MIDTERM_LABEL_SETS:
        return _check_midterm(models, root)
    if label_set in FINAL_LABEL_SETS:
        ok, why = check_final_conditions(root)
        return {m: (ok, why) for m in models}
    why = (f"label set {label_set!r} is never allowed on {TEST_SPLIT} (allowed: 'silver' for the unchanged midterm systems; "
           f"{', '.join(map(repr, FINAL_LABEL_SETS))} once the systems freeze and the test-label manifest exist)")
    return {m: (False, why) for m in models}


def check(models, label_set: str, root=None) -> tuple[bool, str]:
    """(allowed, reason) for computing real_test metrics of all `models` together with `label_set`."""
    res = check_each(list(models) or ["<no model>"], label_set, root)
    bad = [why for ok, why in res.values() if not ok]
    if bad:
        return False, "; ".join(dict.fromkeys(bad))
    return True, "; ".join(dict.fromkeys(why for _, why in res.values()))


def log_read(tool: str, models, label_set: str, purpose: str, root=None) -> dict:
    root = Path(root or ROOT)
    anchor = anchor_root(root)
    rec = {"time_ist": now_ist(), "tool": tool, "models": list(dict.fromkeys(models)), "label_set": label_set,
           "purpose": purpose + (" [run from a scratch copy of the project]" if anchor.resolve() != root.resolve() else "")}
    p = anchor / READ_LOG
    p.parent.mkdir(parents=True, exist_ok=True)
    with open(p, "a", encoding="utf-8") as fh:
        fh.write(json.dumps(rec, ensure_ascii=False) + "\n")
    return rec


def default_purpose(label_set: str) -> str:
    if label_set in MIDTERM_LABEL_SETS:
        return "midterm verification read (silver labels; prediction files unchanged since results/midterm_test_manifest.json)"
    return "final evaluation (systems frozen; real_test panel labels frozen)"


def require(models, label_set: str, *, tool: str, purpose: str | None = None, root=None, log: bool = True) -> str:
    """Raise SystemExit unless real_test metrics of `models` with `label_set` are allowed; log the read when allowed."""
    ok, why = check(models, label_set, root)
    if not ok:
        raise SystemExit(f"TEST LOCK: {tool} may not compute metrics on {TEST_SPLIT} with {label_set!r} labels: {why}")
    if log:
        log_read(tool, models, label_set, purpose or default_purpose(label_set), root)
    return why


def build_midterm_manifest(root=None) -> dict:
    root = Path(root or ROOT)
    files = {f"results/predictions/{p.parent.name}/{p.name}": sha256_file(p)
             for p in sorted((root / "results" / "predictions").glob(f"*/{TEST_SPLIT}.jsonl"))}
    return {"what": "ConsultTrace midterm test manifest: SHA-256 of every results/predictions/<system>/real_test.jsonl that "
                    "existed before the final phase (the midterm systems). consulttrace.eval.test_lock allows a real_test "
                    "metric on SILVER labels only for prediction files listed here with an unchanged hash.",
            "created": now_ist(), "algorithm": "sha256", "n_files": len(files), "files": files}


def write_midterm_manifest(root=None, force: bool = False) -> Path:
    root = Path(root or ROOT)
    out = root / MIDTERM_MANIFEST
    if out.exists() and not force:
        raise SystemExit(f"{MIDTERM_MANIFEST} exists (written {json.loads(out.read_text()).get('created')}); it is never rewritten")
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(build_midterm_manifest(root), indent=1) + "\n", encoding="utf-8")
    return out


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--status", action="store_true", help="print whether real_test metrics would be allowed (computes nothing)")
    ap.add_argument("--labels", default="silver")
    ap.add_argument("--models", nargs="*", default=None, help="default: every prediction folder with a real_test.jsonl")
    ap.add_argument("--write-midterm-manifest", action="store_true")
    a = ap.parse_args(argv)
    if a.write_midterm_manifest:
        out = write_midterm_manifest()
        print(f"wrote {out.relative_to(ROOT)}")
        return
    models = a.models if a.models is not None else sorted(p.parent.name for p in (ROOT / "results" / "predictions").glob(
        f"*/{TEST_SPLIT}.jsonl"))
    for m, (ok, why) in check_each(models, a.labels).items():
        print(f"{'ALLOWED' if ok else 'REFUSED'}  {m}: {why}")


if __name__ == "__main__":
    main()
