"""Gate before the audit: every planned scenario must have at least one raw generation record (attempt 1..3).

Exit code 1 (and the list of missing ids) when generation is incomplete, e.g. after an out-of-memory crash.
Usage: PYTHONPATH=src .venv/bin/python scripts/check_generation_complete.py [data/synthetic/v1]
"""
import collections
import json
import sys
from pathlib import Path

V = Path(sys.argv[1] if len(sys.argv) > 1 else "data/synthetic/v1")
scen = {json.loads(l)["scenario_id"]: json.loads(l) for l in open(V / "scenarios.jsonl")}
seen = collections.defaultdict(set)
for p in sorted((V / "raw").glob("*.jsonl")):
    for l in open(p):
        r = json.loads(l)
        seen[r["scenario_id"]].add(r.get("attempt", 1))
missing = [s for s in scen if 1 not in seen.get(s, set())]
too_many = [s for s, a in seen.items() if len(a) > 3]
print(f"planned {len(scen)} · with attempt 1 {len(scen) - len(missing)} · missing {len(missing)} · >3 attempts {len(too_many)}")
if missing or too_many:
    print("INCOMPLETE:", ", ".join(missing[:20]) + (" …" if len(missing) > 20 else ""))
    sys.exit(1)
