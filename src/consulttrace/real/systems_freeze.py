"""Systems-freeze manifest: SHA-256 of every final system's configuration, thresholds, prediction files and
checkpoint/adapter files, plus the time it was made (decision D30).

The 60 real_test notes are opened for gold labelling only after every final system is frozen. This manifest is the
record of that freeze:
  * scripts/build_annotation_tool.py --unlock-test-notes requires it and stores its SHA-256 (and creation time) in the
    tool's META, so every export made with the phase-2 tool carries it;
  * finalize_labels --gold-blind --phase 2 requires it, checks that it predates every export's build and that the
    exports carry its hash, and records it in the gold manifest;
  * gold-set rule (e) adds every real_test statement that any of these systems flags CRITICAL (pred = 1), read from the
    prediction files whose hashes the manifest records.

A system is one prediction folder (results/predictions/<name>; "<name>@realdev" = the same model with its real-dev
threshold). Recorded per system: every file of the prediction folder, the thresholds in its config.json, every file of
results/checkpoints/<name without @realdev> when that exists (weights, adapter, tokenizer, training data and log), and
the base model's pinned revision from configs/model_revisions.yaml.

Usage (only once every final system is frozen; it refuses to overwrite an existing manifest):
  PYTHONPATH=src .venv/bin/python -m consulttrace.real.systems_freeze --out results/final_freeze_manifest.json \\
      results/predictions/<system> [results/predictions/<system> ...]
"""
from __future__ import annotations

import argparse
import hashlib
import json
import re
from datetime import datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
CHECKPOINTS = ROOT / "results" / "checkpoints"
REVISIONS = ROOT / "configs" / "model_revisions.yaml"
DEFAULT_OUT = ROOT / "results" / "final_freeze_manifest.json"


def _abs(p) -> Path:
    p = Path(p)
    return p if p.is_absolute() else ROOT / p


def _rel(p) -> str:
    p = Path(p).resolve()
    return str(p.relative_to(ROOT)) if p.is_relative_to(ROOT) else str(p)


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _hash_tree(folder: Path) -> dict[str, str]:
    return {_rel(f): sha256_file(f) for f in sorted(folder.rglob("*")) if f.is_file() and f.name != ".DS_Store"}


def _pinned_revisions() -> dict[str, str]:
    if not REVISIONS.exists():
        return {}
    out = {}
    for line in REVISIONS.read_text(encoding="utf-8").splitlines():
        m = re.match(r"^\s*([\w.\-]+/[\w.\-]+)\s*:\s*([0-9a-f]{7,40})\s*$", line)
        if m:
            out[m.group(1)] = m.group(2)
    return out


def describe_system(pred_dir) -> dict:
    """One frozen system: its prediction files, config thresholds, checkpoint/adapter files and base-model revision."""
    d = _abs(pred_dir)
    if not d.is_dir():
        raise SystemExit(f"{pred_dir}: no such prediction folder")
    cfg_path = d / "config.json"
    cfg = json.loads(cfg_path.read_text(encoding="utf-8")) if cfg_path.exists() else {}
    base_name = d.name.split("@")[0]
    ckpt = CHECKPOINTS / base_name
    base = cfg.get("base") or cfg.get("repo")
    return {"name": d.name, "prediction_dir": _rel(d), "prediction_files": _hash_tree(d),
            "splits": sorted(f.stem for f in d.glob("real_*.jsonl")),
            "thresholds": {k: v for k, v in cfg.items() if k.startswith("threshold")},
            "checkpoint_dir": _rel(ckpt) if ckpt.is_dir() else None,
            "checkpoint_files": _hash_tree(ckpt) if ckpt.is_dir() else {},
            "base_model": base, "base_model_revision": _pinned_revisions().get(base) if base else None}


def build_manifest(pred_dirs, created_at: str | None = None) -> dict:
    systems = [describe_system(p) for p in pred_dirs]
    names = [s["name"] for s in systems]
    if len(set(names)) != len(names):
        raise SystemExit(f"a system is listed twice: {names}")
    return {"what": "ConsultTrace systems-freeze manifest: every final system, frozen before the real_test notes are "
                    "opened for gold labelling",
            "created_at": created_at or datetime.now().astimezone().isoformat(timespec="seconds"),
            "model_revisions": {"path": _rel(REVISIONS), "sha256": sha256_file(REVISIONS) if REVISIONS.exists() else None},
            "systems": systems}


def manifest_bytes(manifest: dict) -> bytes:
    return (json.dumps(manifest, indent=1, ensure_ascii=False) + "\n").encode("utf-8")


def write_manifest(manifest: dict, out: Path, force: bool = False) -> str:
    out = _abs(out)
    if out.exists() and not force:
        raise SystemExit(f"{_rel(out)} exists: the systems are frozen already (pass --force only to replace a wrong freeze)")
    data = manifest_bytes(manifest)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_bytes(data)
    return hashlib.sha256(data).hexdigest()


def verify_predictions(manifest: dict) -> list[str]:
    """Prediction files whose current content no longer matches the manifest (empty = all match)."""
    bad = []
    for s in manifest.get("systems", []):
        for rel, digest in s.get("prediction_files", {}).items():
            f = _abs(rel)
            if not f.exists() or sha256_file(f) != digest:
                bad.append(rel)
    return bad


def load(path) -> dict:
    """{"path", "sha256", "created_at", "manifest"}; refuses a manifest whose prediction files have changed since."""
    p = _abs(path)
    if not p.exists():
        raise SystemExit(f"{_rel(p)}: no systems-freeze manifest (python -m consulttrace.real.systems_freeze, once every "
                         "final system is frozen)")
    raw = p.read_bytes()
    manifest = json.loads(raw.decode("utf-8"))
    changed = verify_predictions(manifest)
    if changed:
        raise SystemExit(f"{_rel(p)}: {len(changed)} prediction files changed after the freeze, e.g. {changed[:3]}")
    return {"path": _rel(p), "sha256": hashlib.sha256(raw).hexdigest(), "created_at": manifest.get("created_at"),
            "manifest": manifest}


def prediction_dirs(manifest: dict) -> list[str]:
    return [s["prediction_dir"] for s in manifest.get("systems", [])]


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("systems", nargs="+", help="prediction folders of the final systems (results/predictions/<name>)")
    ap.add_argument("--out", type=Path, default=DEFAULT_OUT, help="default: %(default)s")
    ap.add_argument("--force", action="store_true", help="replace an existing manifest")
    a = ap.parse_args(argv)
    man = build_manifest(a.systems)
    digest = write_manifest(man, a.out, a.force)
    for s in man["systems"]:
        print(f"{s['name']}: {len(s['prediction_files'])} prediction files, {len(s['checkpoint_files'])} checkpoint files, "
              f"thresholds {s['thresholds'] or '-'}, splits {s['splits']}")
    print(f"wrote {_rel(_abs(a.out))} (sha256 {digest}) at {man['created_at']}")


if __name__ == "__main__":
    main()
