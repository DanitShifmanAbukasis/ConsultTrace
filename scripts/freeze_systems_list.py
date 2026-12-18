"""List the prediction folders of every system in configs/final_analysis.yaml, for the systems freeze.

Every folder the final analysis can read is listed: the configured folders (members, scored, pred_only, cross-fit folds)
and, for each "<name>@realdev" folder, its base folder "<name>" (which holds the synthetic-dev scores the analysis reads).
Folders that do not exist (systems not run, e.g. optional runs) are reported on stderr and left out; the final analysis
reports those systems as unavailable.

Usage (from the repository root):
    PYTHONPATH=src .venv/bin/python scripts/freeze_systems_list.py              # print one folder per line
    PYTHONPATH=src .venv/bin/python -m consulttrace.real.systems_freeze --out results/final_freeze_manifest.json \\
        $(PYTHONPATH=src .venv/bin/python scripts/freeze_systems_list.py --paths)
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[1]
PRED = ROOT / "results" / "predictions"


def configured_folders(cfg: dict) -> list[str]:
    out: list[str] = []
    for spec in (cfg.get("systems") or {}).values():
        for key in ("scored", "pred_only"):
            if spec.get(key):
                out.append(spec[key])
        out += list(spec.get("members") or [])
        for members in ((spec.get("crossfit") or {}).get("folds") or {}).values():
            out += list(members or [])
    full = []
    for f in out:
        full.append(f)
        if f.endswith("@realdev"):
            full.append(f[: -len("@realdev")])
    return sorted(dict.fromkeys(full))


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--config", default=str(ROOT / "configs" / "final_analysis.yaml"))
    ap.add_argument("--paths", action="store_true", help="print results/predictions/<folder> paths")
    a = ap.parse_args(argv)
    folders = configured_folders(yaml.safe_load(open(a.config)))
    missing = [f for f in folders if not (PRED / f).is_dir()]
    for f in missing:
        print(f"not present (left out): {f}", file=sys.stderr)
    for f in folders:
        if f not in missing:
            print(f"results/predictions/{f}" if a.paths else f)


if __name__ == "__main__":
    main()
