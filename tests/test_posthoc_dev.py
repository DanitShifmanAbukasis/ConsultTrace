"""The post-hoc real_dev checks: reproducible from the committed files and never reading a real_test file."""
import json

from consulttrace.eval import posthoc_dev as P


def test_committed_outputs_are_a_fresh_run_and_match_the_registered_flag_counts():
    out = P.run()   # raises if a recomputed operating point disagrees with final_analysis.json
    assert json.dumps(out, indent=1) + "\n" == (P.ROOT / P.OUT_JSON).read_text(encoding="utf-8")
    p1 = next(p for p in out["pairs"] if p["id"] == "P1")
    assert [r["k"] for r in p1["matched"]] == sorted(p1["flags_at_real_dev_threshold"].values())

