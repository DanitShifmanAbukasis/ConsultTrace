"""KB label corrections for already-generated notes (data v1 is frozen; KB text rewrites go to KB v2).

The QA-KB testing agent found KB items whose v1 label contradicts the annotation guidelines as applied to the real
notes (e.g. rule A1: a new drug started this admission that continues after discharge is CRITICAL wherever it appears).
`configs/kb/corrections_v1.jsonl` lists them; planted items are matched by (archetype_id, exact KB content):

  relabel                            -> the statement realising the item gets the corrected label
  relabel_if_no_explicit_cue         -> same, only when the generator did not add the explicit timing cue
  exclude_note_if_continue_phrasing  -> note excluded if a HISTORY item was written as "continue home <drug> unchanged"
                                        while the archetype stops/changes that drug (clinically contradictory note)
  exclude_note_if_present            -> note excluded (clinically unsafe / contradictory content)

`apply()` is idempotent (original labels kept in *_v1 fields) and is called by the audit (so the auditor judges the
corrected labels) and by finalize (also after a repair re-validation).
"""
from __future__ import annotations

import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
DEFAULT = ROOT / "configs" / "kb" / "corrections_v1.jsonl"
RELABEL = ("relabel", "relabel_if_no_explicit_cue")


def load(path: Path | str | None = DEFAULT) -> dict:
    if not path or not Path(path).exists():
        return {}
    out = {}
    for line in open(path, encoding="utf-8"):
        if line.strip():
            c = json.loads(line)
            out[(c["archetype_id"], c["content"])] = c
    return out


def apply(n: dict, archetype_id: str, corr: dict) -> tuple[str | None, int]:
    """Correct one note record in place. Returns (exclusion reason or None, number of statements relabelled)."""
    if not corr:
        return None, 0
    relabel, excl = {}, None
    for it in n.get("items", []):
        it.setdefault("label_v1", it["label"])
        it.setdefault("type_v1", it["type"])
        c = corr.get((archetype_id, it["content"]))
        new = None
        if c and c["action"] in RELABEL:
            cue_key = "explicit_post_discharge_cue" if it["label_v1"] == "CRITICAL" else "explicit_inpatient_cue"
            if c["action"] == "relabel" or not it.get(cue_key):
                new = c
        elif c and c["action"] == "exclude_note_if_present":
            excl = excl or f"kb_correction:{c['rule']}"
        elif c and c["action"] == "exclude_note_if_continue_phrasing":
            if it["label_v1"] == "HISTORY" and str(it.get("phrasing", "")).startswith("'continue"):
                excl = excl or f"kb_correction:{c['rule']}"
        if new and new["new_label"] != it["label_v1"]:
            it["label"] = new["new_label"]
            it["type"] = new.get("new_type") or new["new_label"]
            it["kb_correction"] = new["rule"]
            relabel[it["item_id"]] = it
        else:
            it["label"], it["type"] = it["label_v1"], it["type_v1"]
            it.pop("kb_correction", None)
    k = 0
    for st in n.get("statements", []):
        if "binary_v1" not in st:
            st["binary_v1"], st["type_v1"], st["label_source_v1"] = st["binary"], st["type"], st.get("label_source")
        it = relabel.get(st.get("item_id"))
        if it:
            st["binary"] = int(it["label"] == "CRITICAL")
            st["type"] = "CRITICAL" if st["binary"] else it["label"]
            st["label_source"] = "kb_correction_v1"
            k += 1
        elif st.get("label_source") == "kb_correction_v1":
            st["binary"], st["type"], st["label_source"] = st["binary_v1"], st["type_v1"], st["label_source_v1"]
    n["kb_corrections"] = {"excluded": excl, "relabelled_statements": k,
                           "relabelled_items": sorted(f"{i['item_id']}:{i['label_v1']}->{i['label']}({i['kb_correction']})"
                                                      for i in relabel.values())}
    return excl, k
