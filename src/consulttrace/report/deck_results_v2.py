"""Data/EDA/results slides of the midterm deck (all numbers read from pipeline outputs)."""
from __future__ import annotations

import collections
import json
import re
from pathlib import Path

from consulttrace.report import deck_lib as D

ROOT = Path(__file__).resolve().parents[3]
EFIG = ROOT / "reports" / "eda" / "figures"
RFIG = ROOT / "reports" / "results" / "figures"
SEC3, SEC4, SEC5, SEC6 = "Part 3 · Data & EDA", "Part 4 · Baselines", "Part 5 · Results & errors", "Part 6 · Plan"

DISPLAY = {
    "majority": "Majority class (never critical)",
    "rules_section": "R1: plan-section rule",
    "rules_section_cues": "R2: section + cue rule",
    "rules_section_cues@realdev": "R2: section + cue rule (threshold on real dev)",
    "tfidf_lr": "TF-IDF + logistic regression",
    "tfidf_lr@realdev": "TF-IDF + LR (threshold on real dev)",
    "tfidf_lr_no_distractors": "TF-IDF + LR, no look-alikes",
    "tfidf_lr_no_distractors@realdev": "TF-IDF + LR, no look-alikes (threshold on real dev)",
    "bioclinicalbert": "Bio_ClinicalBERT (fine-tuned)",
    "bioclinicalbert@realdev": "Bio_ClinicalBERT (threshold on real dev)",
    "bioclinicalbert_no_distractors": "Bio_ClinicalBERT, no look-alikes",
    "bioclinicalbert_no_distractors@realdev": "Bio_ClinicalBERT, no look-alikes (threshold on real dev)",
    "llm_llama70b_zero": "Llama-3.3-70B, zero-shot prompt",
    "llm_llama70b_few": "Llama-3.3-70B, few-shot prompt",
    "llm_gptoss120b_zero": "gpt-oss-120b, zero-shot prompt",
    "llm_llama70b_rules_zero": "Llama-3.3-70B, zero-shot + labelling rules",
    "llm_qwen2.5-1.5b_zero": "Qwen2.5-1.5B, zero-shot prompt",
    "llm_qwen2.5-1.5b_few": "Qwen2.5-1.5B, few-shot prompt",
    "qwen2.5-1.5b_yesno_zero": "Qwen2.5-1.5B, zero-shot yes/no score",
    "qwen2.5-1.5b_yesno_zero@realdev": "Qwen2.5-1.5B, zero-shot yes/no score (threshold on real dev)",
    "qwen2.5-1.5b_lora": "Qwen2.5-1.5B + LoRA (fine-tuned)",
    "qwen2.5-1.5b_lora@realdev": "Qwen2.5-1.5B + LoRA (threshold on real dev)",
}


def _f(x, nd=2):
    return "—" if x is None else f"{x:.{nd}f}"


def _native_in(path: Path):
    from PIL import Image
    with Image.open(path) as im:
        dpi = (im.info.get("dpi") or (100, 100))[0] or 100
        return im.size[0] / dpi, im.size[1] / dpi


def _fig(d, s, path: Path, x, y, w=None, h=None):
    if path.exists():
        nw, nh = _native_in(path)
        scale = (w / nw) if w else ((h / nh) if h else 1.0)
        if w and h:
            scale = min(w / nw, h / nh)
        if scale < 0.85 and not d.backup:  # figures are drawn at slide size; shrinking them shrinks their fonts
            d.warnings.append(f"slide {d.n}: {path.name} placed at {100 * scale:.0f}% of its native size → its text shrinks")
        d.image(s, path, x, y, w=w, h=h)
    else:
        d.rect(s, x, y, w or 5, h or 3, fill=D.PANEL, border=D.BORDER)
        d.text(s, x, y + (h or 3) / 2 - 0.2, w or 5, 0.4, f"[pending: {path.name}]", size=11, color=D.GREY, align="c")


def _entity_group(n: dict):
    """The CRITICAL item whose entity (drug/test) is shared by the most look-alike *labels* in the same note."""
    best = None
    for crit in (it for it in n["items"] if it["label"] == "CRITICAL" and it.get("entity")):
        look = sorted((it for it in n["items"] if it["label"] != "CRITICAL" and it.get("entity") == crit["entity"]),
                      key=lambda it: it["item_id"])
        n_labels = len({it["label"] for it in look})
        if n_labels and (best is None or n_labels > best[0]):
            best = (n_labels, crit, look)
    return best


def _example_note(split: str = "dev") -> tuple[dict | None, dict | None, list]:
    """A clean synthetic dev note in which one drug/test appears under several labels ('same drug, four labels')."""
    p = ROOT / "data" / "synthetic" / "v1" / "notes_final.jsonl"
    if not p.exists():
        p = ROOT / "data" / "synthetic" / "v1" / "notes_validated.jsonl"
    if not p.exists():
        return None, None, []
    scen = {json.loads(l)["scenario_id"]: json.loads(l) for l in open(ROOT / "data" / "synthetic" / "v1" / "scenarios.jsonl")}
    best = None
    for l in open(p):
        n = json.loads(l)
        if n.get("final_status", "keep") != "keep" or n.get("status") != "pass" or n.get("flags"):
            continue
        s = scen[n["note_id"]]
        if s["split"] != split or not all(it.get("match") == "exact" for it in n["items"]):
            continue
        g = _entity_group(n)
        if g is None:
            continue
        score = (g[0], -abs(n["n_words"] - 330), n["note_id"])
        if best is None or score > best[0]:
            best = (score, n, s, [g[1]] + g[2][:3])
    return (best[1], best[2], best[3]) if best else (None, None, [])


def s_show_it(d, c):
    n, scen, items = _example_note()
    ent = items[0].get("entity", "") if items else ""
    n_lab = len({it["label"] for it in items})
    s = d.content_slide(f"Show it: same {('drug' if items and items[0].get('type', '').startswith('MED') else 'entity')}, "
                        f"{D.NUM_WORDS.get(n_lab, n_lab)} labels", "An actual synthetic dev note (labels fixed by the sampler before the text is written): "
                        "left = the scenario, right = where each item landed.", SEC3)
    if n is None:
        d.text(s, 0.7, 2.0, 11, 0.5, "[pending: synthetic notes]", size=14, color=D.GREY)
        return
    d.rect(s, 0.65, 1.8, 4.7, 5.1, fill=D.PANEL)
    d.text(s, 0.82, 1.88, 4.4, 0.3, f"SCENARIO · {scen['specialty_display'].upper()}", size=11, bold=True, color=D.TEAL)
    d.text(s, 0.82, 2.18, 4.4, 0.62, scen["consult_question"][0].upper() + scen["consult_question"][1:], size=13, bold=True, color=D.NAVY)
    d.text(s, 0.82, 2.82, 4.4, 0.3, f"style: {scen['style']['format'].replace('_', ' ')} · {scen['style']['length']} · "
           f"{scen['style']['abbreviation']} abbreviations", size=11, color=D.SLATE)
    y = 3.22
    for i, it in enumerate(items):
        d.chip(s, 0.82, y + 0.02, 1.85, it["label"], h=0.32, size=11)
        if i:
            d.text(s, 2.78, y + 0.03, 2.5, 0.3, f"same {ent} — not critical", size=11, color=D.TEAL, italic=True)
        txt = _cut(it["content"], 95)
        d.text(s, 0.82, y + 0.36, 4.4, 0.55, txt, size=12, color=D.DARK)
        y += 0.9
    d.rect(s, 5.55, 1.8, 7.1, 5.1, fill=D.WHITE, border=D.BORDER)
    d.text(s, 5.72, 1.88, 6.8, 0.3, f"GENERATED NOTE (excerpt) · {n['n_words']} words, {n['n_statements']} statements", size=11,
           bold=True, color=D.TEAL)
    sts = n["statements"]
    want = {it["item_id"] for it in items}
    rows = [st for st in sts if st.get("item_id") in want]
    show = set()
    for st in rows[:6]:
        show.add(st["idx"])
        prev = [x for x in sts if x["idx"] < st["idx"]]
        if prev and not prev[-1].get("item_id") and len(show) < 9:
            show.add(prev[-1]["idx"])
    lines, last = [], None
    for st in [x for x in sts if x["idx"] in show]:
        if last is not None and st["idx"] - last > 1:
            lines.append([{"t": "…", "size": 11, "color": D.GREY}])
        txt = _cut(st["text"], 150)
        if st.get("item_id"):
            lab = "CRITICAL" if st["binary"] else st["type"]
            lines.append([{"t": f"{D.LABEL_NAMES.get(lab, lab)}  ", "bold": True, "color": D.CHIP_TEXT.get(lab, D.LABEL_COLORS.get(lab, D.GREY)),
                           "size": 11}, {"t": txt, "size": 13, "color": D.DARK}])
        else:
            lines.append([{"t": "other  ", "size": 11, "color": D.SLATE}, {"t": txt, "size": 12, "color": D.SLATE}])
        last = st["idx"]
    hidden = [x for x in sts if x["idx"] not in show]
    hc = collections.Counter("CRITICAL" if x["binary"] else x["type"] for x in hidden)
    parts_ = [f"{hc[l]} {D.LABEL_NAMES.get(l, l).lower() if l != 'CRITICAL' else 'more critical'}" for l in
              ("CRITICAL", "INPATIENT_PLAN", "DONE_INPATIENT", "RULED_OUT", "HISTORY") if hc.get(l)]
    parts_.append(f"{hc.get('OTHER', 0)} narrative / exam / data (OTHER)")
    lines.append([{"t": f"+ {len(hidden)} more statements: " + ", ".join(parts_) + ".", "size": 11, "color": D.SLATE, "italic": True}])
    d.text(s, 5.72, 2.25, 6.8, 4.55, lines, size=13, space_after=6)
    d.notes(s, f"Note id {n['note_id']} ({scen['split']} split, generator {n['generator']}). Items are matched verbatim; the three "
               f"look-alikes share the entity '{ent}' with the CRITICAL item, so word overlap cannot decide the label — timing and status do. "
               "The full note and all statements are in data/synthetic/v1/notes_final.jsonl.")


def _real_example():
    """A real DEV note whose plan section mixes CRITICAL and INPATIENT_PLAN statements (never a test note)."""
    notes = {json.loads(l)["id"]: json.loads(l) for l in open(ROOT / "data" / "real" / "real80.jsonl")}
    labs = {json.loads(l)["statement_id"]: json.loads(l) for l in open(ROOT / "data" / "real" / "labels" / "real80_silver.jsonl")}
    sts = [json.loads(l) for l in open(ROOT / "data" / "real" / "real80_statements.jsonl")]
    by = {}
    for st in sts:
        by.setdefault(st["note_id"], []).append(st)
    best = None
    for nid, ss in by.items():
        if notes[nid]["split"] != "real_dev":
            continue
        plan = [x for x in ss if re.search(r"RECOMMEND|PLAN", x["section"] or "")]
        kinds = {labs[x["statement_id"]]["label"] for x in plan}
        if {"CRITICAL", "INPATIENT_PLAN"} <= kinds and 5 <= len(plan) <= 12:
            score = len(kinds) * 10 - len(plan)
            if best is None or score > best[0]:
                best = (score, nid, plan)
    if not best:
        return None
    _, nid, plan = best
    return notes[nid], plan, labs


def s_real_preproc(d, c, compact: bool = False) -> dict:
    """compact=True: the short deck's lighter version (shorter raw excerpt, fewer and larger statements, one-line rule).
    A shown statement whose silver label the error analysis flagged as suspect carries a 're-check' tag."""
    ex = _real_example()
    note, plan, labs = ex if ex else (None, None, None)
    sus = {x.get("statement_id") if isinstance(x, dict) else x for x in ((c.err or {}).get("silver_label_suspects") or [])}
    fs, cpl, lh, pad = (13, 56, 0.31, 0.12) if compact else (11.5, 80, 0.27, 0.1)  # statement font, chars per line, line h
    raw_chars, head_chars = (330, 150) if compact else (640, 330)
    order = sorted(plan or [], key=lambda st: ({"CRITICAL": 0, "INPATIENT_PLAN": 1}.get(labs[st["statement_id"]]["label"], 2), st["idx"]))
    shown, used = [], 0.0
    for st in order:
        h = lh * max(1, -(-len(st["text"]) // cpl)) + pad
        if st["statement_id"] in sus:
            h = max(h, 0.95)  # room for the re-check tag under the chip
        if used + h > 3.62:
            continue
        shown.append((st, h))
        used += h
    n_lab = len({labs[st["statement_id"]]["label"] for st, _ in shown}) if shown else 0
    s = d.content_slide(f"Real notes: one plan section mixes {D.NUM_WORDS.get(n_lab, n_lab)} labels" if n_lab else
                        "Real notes: before / after preprocessing", "MTSamples text arrives flattened; we restore sections, segment "
                        "statements and label them (a real DEV note; full sentences).", SEC3)
    if ex is None:
        d.text(s, 0.7, 2.0, 11, 0.5, "[pending real example]", size=14, color=D.GREY)
        return {}
    raw = " ".join(note["raw_text"].split())  # the CSV cell, whitespace collapsed
    i = max(raw.upper().find("RECOMMENDATION"), raw.upper().find("PLAN:"))
    crit = [st for st, _ in shown if labs[st["statement_id"]]["label"] == "CRITICAL"]
    snippet = raw[max(0, i - 30): i + raw_chars]
    if crit:  # BEFORE must show the decisive CRITICAL sentence that AFTER shows; elide the middle if needed
        ct = " ".join(crit[0]["text"].split())
        j = raw.find(ct[:40])
        if j > i:
            end = j + len(ct) + 2
            snippet = (raw[max(0, i - 30): end] if end - i <= raw_chars else
                       raw[max(0, i - 30): i + head_chars].rsplit(" ", 1)[0] + " […] " + raw[j: end])
    d.rect(s, 0.65, 1.8, 4.15, 4.25, fill=D.PANEL)
    d.text(s, 0.82, 1.88, 3.85, 0.3, "BEFORE · raw MTSamples CSV cell", size=11, bold=True, color=D.TEAL)
    d.text(s, 0.82, 2.22, 3.85, 3.75, "…" + snippet + "…", size=13 if compact else 11, color=D.DARK, font="Menlo")
    d.arrow(s, 4.88, 3.7, 0.32, 0.4)
    d.rect(s, 5.3, 1.8, 7.35, 4.25, fill=D.WHITE, border=D.BORDER)
    d.text(s, 5.47, 1.88, 7.05, 0.3, f"AFTER · {note['sample_name'][:50]} ({note['specialty'].replace('_', ' ')})", size=11, bold=True,
           color=D.TEAL)
    y = 2.25
    mixed = False
    for st, h in sorted(shown, key=lambda x: x[0]["idx"]):
        lab = labs[st["statement_id"]]
        d.chip(s, 5.47, y + 0.02, 1.85, lab["label"], h=0.32, size=11)
        if st["statement_id"] in sus:
            d.text(s, 5.47, y + 0.38, 1.85, 0.5, ["label under", "human re-check"], size=11, color=D.SLATE, italic=True, align="c")
        d.text(s, 7.42, y - 0.02, 5.15, h, st["text"], size=fs, color=D.DARK)
        if lab["label"] == "CRITICAL" and re.search(r"\b(follow[- ]?up|after (this )?hospitali[sz]ation|outpatient|clinic|as an outpatient)\b",
                                                   st["text"], re.I) and len(st["text"]) > 90:
            mixed = True
        y += h
    left = len(plan) - len(shown)
    if left > 0:
        d.text(s, 7.42, y, 5.15, 0.3, f"+ {left} more statements in this section", size=11, color=D.SLATE, italic=True)
    d.rect(s, 0.65, 6.15, 12.0, 0.8, fill=D.PANEL_TEAL, border=D.BORDER_TEAL)
    if compact:
        d.text(s, 0.85, 6.2, 11.6, 0.72, [[{"t": "Preprocessing: ", "bold": True, "color": D.NAVY},
                                          {"t": "sections recovered, lists split, sentences segmented. "},
                                          {"t": "Rule 1: " if mixed else "Labels: ", "bold": True, "color": D.NAVY},
                                          {"t": ("a statement that also holds a post-discharge action (here: the follow-up visit) is "
                                                 "CRITICAL." if mixed else "two runs of one LLM + adjudication (silver); humans verify next.")}]],
               size=13)
        return {"suspect_shown": any(st["statement_id"] in sus for st, _ in shown), "note_id": note["id"]}
    d.text(s, 0.85, 6.2, 11.6, 0.72, [[{"t": "Preprocessing: ", "bold": True, "color": D.NAVY},
                                      {"t": "section headers recovered, inline numbered lists split, sentences segmented with clinical "
                                            "abbreviations and units ('p.o. b.i.d.', 'mg/dL.'). "},
                                      {"t": "Rule 1: " if mixed else "Labels: ", "bold": True, "color": D.NAVY},
                                      {"t": ("a statement that also contains a post-discharge action (here: the follow-up visit) is CRITICAL, "
                                             "even if it starts with an in-hospital order." if mixed else
                                             "two blind LLM annotators + LLM adjudication (silver); humans verify next.")}]], size=11.5)
    d.notes(s, f"Note {note['id']} (real dev). Labels: two blind LLM annotators + LLM adjudication with written rules (silver); "
               "human verification is next. The same segmenter is used for synthetic notes.")
    return {"suspect_shown": any(st["statement_id"] in sus for st, _ in shown), "note_id": note["id"]}


def s_dataset(d, c):
    s = d.content_slide("The dataset: sizes, labels and splits", "Synthetic splits are fixed before generation and archetype-disjoint; "
                        "real notes are only for testing (20 dev notes for thresholds and decisions).", SEC3)
    syn = c.ds.get("synthetic", {})
    real = c.ds.get("real_silver", {})
    gen_of = {"train": "Gemma-4 + gpt-oss", "dev": "Gemma-4 + gpt-oss", "test_id": "Gemma-4 + gpt-oss",
              "test_ood_generator": "Qwen3.6 (family unseen by BERT, TF-IDF)", "test_ood_specialty": "Gemma-4 + gpt-oss"}
    what = {"train": "12 archetypes × 6 specialties", "dev": "model selection, thresholds", "test_id": "archetypes never trained on",
            "test_ood_generator": "a writing style never trained on", "test_ood_specialty": "infectious disease + psychiatry"}
    rows = [["Split", "Notes", "Statements", "Critical (%)", "Generator / source", "Used for / tests"]]
    for sp in ("train", "dev", "test_id", "test_ood_generator", "test_ood_specialty"):
        v = syn.get(sp)
        rows.append([D.SPLIT_NAMES[sp], f"{v['notes']:,}" if v else "—", f"{v['statements']:,}" if v else "—",
                     f"{v['critical']:,} ({100 * v['critical'] / max(1, v['statements']):.1f}%)" if v else "—", gen_of[sp], what[sp]])
    for sp, lab in (("real_dev", "thresholds, decisions, error analysis"), ("real_test", "the research question (scored only)")):
        v = real.get(sp)
        if v:
            rows.append([D.SPLIT_NAMES[sp], f"{v['notes']}", f"{v['statements']:,}", f"{v['critical']} ({100 * v['critical'] / max(1, v['statements']):.1f}%)",
                         "MTSamples (silver labels)", lab])
    d.table(s, 0.65, 1.78, 12.0, rows, col_w=[3.05, 0.8, 1.15, 1.35, 2.45, 3.2], font=11.5, row_h=0.37, header_h=0.37,
            bold_first_col=True, highlight_rows=(len(rows) - 1,), align=["l", "c", "c", "c", "l", "l"])
    y = 1.83 + 0.37 * len(rows) + 0.12
    notes = [json.loads(l) for l in open(ROOT / "data" / "real" / "real80.jsonl")]
    grp = collections.Counter((n["specialty_group"], n["split"]) for n in notes)
    n_other_spec = len({n["specialty"] for n in notes if n["specialty_group"] == "other"})
    comp = (f"training specialties {grp[('core', 'real_dev')]} / {grp[('core', 'real_test')]}, held-out (infectious disease, psychiatry) "
            f"{grp[('heldout', 'real_dev')]} / {grp[('heldout', 'real_test')]}, {n_other_spec} other specialties "
            f"{grp[('other', 'real_dev')]} / {grp[('other', 'real_test')]}")
    fin = c.final.get("overall", {})
    d.rect(s, 0.65, y, 12.0, 6.95 - y, fill=D.PANEL_TEAL, border=D.BORDER_TEAL)
    d.bullets(s, 0.85, y + 0.08, 11.6, 6.85 - y, [
        ("Real notes by specialty group (dev / test): ", comp + " → results are also reported per group."),
        ("Labels: ", "CRITICAL (6 subtypes: new drug, drug change, follow-up test, follow-up visit, monitoring, restriction) · HISTORY · "
                     "RULED OUT · DONE IN HOSPITAL · IN-HOSPITAL PLAN · OTHER; binary target = CRITICAL; unit = one statement."),
        ("Quality gates: ", f"{_n(c.plan.get('n_scenarios'))} scenarios planned → {_n(fin.get('keep'))} notes kept after validation, "
                            "KB corrections and audit; no missing values, no duplicate notes."),
        ("Test-set policy: ", "no direct train–test record or archetype overlap, and no model, prompt or threshold tuned on a test "
                              "split. But the labelling rules v1.2 (incl. A1) were informed by all 80 real notes and carried into the synthetic "
                              "labels (D22), and the 60 test notes have already been scored during development → real-test results are "
                              "exploratory. The held-out writer shares the Qwen family with the Qwen-based classifiers.")],
        size=11.5, gap=2)
    d.notes(s, "Numbers from data/processed/dataset_summary.json, data/synthetic/v1/finalize_summary.json and data/real/real80.jsonl.")


def _eda_slide(d, c, title, subtitle, figs, findings, notes):
    s = d.content_slide(title, subtitle, SEC3)
    n = len(figs)
    w = 12.0 / n - 0.15 * (n - 1) / n
    for i, (name, cap) in enumerate(figs):
        x = 0.65 + i * (w + 0.15)
        _fig(d, s, EFIG / name, x, 1.78, w=w)
        d.text(s, x, 1.78 + w * 0.62 + 0.02, w, 0.3, cap, size=10, color=D.SLATE, italic=True)
    y = 5.15
    d.rect(s, 0.65, y, 12.0, 1.75, fill=D.PANEL_TEAL, border=D.BORDER_TEAL)
    d.bullets(s, 0.85, y + 0.1, 11.6, 1.6, findings, size=12.5)
    d.notes(s, notes)


def _g(dct, *path, default=None):
    for p in path:
        if not isinstance(dct, dict) or p not in dct:
            return default
        dct = dct[p]
    return dct


def _n(x) -> str:
    return f"{x:,}" if isinstance(x, int) else "—"


def _pct(x, nd=0):
    return "—" if x is None else f"{100 * x:.{nd}f}%"


def _findings_box(d, s, y, h, items, title="What we learned → what we changed", x=0.65, w=12.0, size=12):
    d.rect(s, x, y, w, h, fill=D.PANEL_TEAL, border=D.BORDER_TEAL)
    d.text(s, x + 0.2, y + 0.08, w - 0.4, 0.3, title.upper(), size=11, bold=True, color=D.TEAL)
    d.bullets(s, x + 0.2, y + 0.38, w - 0.4, h - 0.42, items, size=size, gap=3)


def _human_check() -> dict | None:
    """Blind human check of the real labels (annotation tool exports -> consulttrace.real.human_agreement), if done."""
    p = ROOT / "data" / "real" / "annotation" / "human_check" / "agreement.json"
    if not p.exists():
        return None
    r = json.loads(p.read_text())
    blind = {x["rater"] for x in r.get("raters", []) if str(x.get("mode", "")).lower() == "blind"}
    hs = [v["all"] for k, v in r.get("vs_silver", {}).items() if k in blind and v.get("all", {}).get("n")]
    hh = [x["subsets"]["all"] for x in r.get("pairwise", []) if x["a"] in blind and x["b"] in blind and not x.get("same_annotator")
          and x["subsets"]["all"].get("n")]
    if not hs:
        return None
    mean = lambda xs, k: sum(x[k] for x in xs if x.get(k) is not None) / max(1, sum(x.get(k) is not None for x in xs))  # noqa: E731
    return {"n_raters": len(hs), "n_statements": max(x["n"] for x in hs), "n_notes": max(x["n_notes"] for x in hs),
            "kappa_hs": mean(hs, "kappa_binary"), "pa_hs": mean(hs, "critical_positive_agreement"),
            "kappa_hh": mean(hh, "kappa_binary") if hh else None}


_KBR: list = []


def _kb_relabelled_final() -> int | None:
    """Statements in the FINAL synthetic dataset whose label comes from the KB correction list."""
    p = ROOT / "data" / "processed" / "synthetic_statements.jsonl"
    if not p.exists():
        return None
    if not _KBR:
        _KBR.append(sum('"kb_correction_v1"' in l for l in open(p)))
    return _KBR[0]


_LS: list = []


def _variability_line(e: dict) -> str:
    dn = _g(e, "variability", "distinct_n", "distinct", default={}) or {}
    d2 = {k: (v.get("distinct_2") or {}).get("mean") for k, v in dn.items()}
    real = d2.get("real (80 annotated)")
    syn = [v for k, v in d2.items() if k in ("gemma-4-26b-a4b", "gpt-oss-120b") and v is not None]
    qwen = d2.get("qwen3.6-35b-a3b")
    rep_share = _g(e, "variability", "critical_sentences", "sentences_repeated_in_other_notes_share")
    if real is None or not syn:
        return "see the EDA report."
    return (f"synthetic text is less diverse (distinct word pairs {min(syn):.2f}–{max(syn):.2f} for the training writers"
            + (f", {qwen:.2f} for the held-out Qwen3.6" if qwen is not None else "") + f", vs {real:.2f} real; equal token budgets)"
            + (f"; {_pct(rep_share)} of CRITICAL sentences recur in other notes → memorisation risk; data v2 paraphrases KB items."
               if rep_share is not None else "."))


def _shared_recall_txt() -> str:
    r = ((_sens().get("synthetic_shared_critical") or {}).get("test_id") or {}).get("bioclinicalbert")
    if not r or r.get("recall_all") is None or r.get("recall_without_shared") is None:
        return ""
    a, b = r["recall_all"], r["recall_without_shared"]
    if f"{a:.2f}" == f"{b:.2f}" or abs(a - b) < 0.005:
        return f"; BERT synthetic-test recall unchanged without them ({a:.3f} vs {b:.3f}, full test split)"
    return f"; BERT synthetic-test recall {a:.3f} with them, {b:.3f} without (full test split)"


def _label_sources() -> dict:
    """Where the synthetic statement labels come from (final data)."""
    p = ROOT / "data" / "processed" / "synthetic_statements.jsonl"
    if not p.exists():
        return {}
    if not _LS:
        _LS.append(dict(collections.Counter(json.loads(l).get("label_source") or "default" for l in open(p))))
    return _LS[0]


def jload_qa() -> dict:
    p = ROOT / "reviews" / "testing_agents" / "qa_synthetic_review_summary.json"
    return json.loads(p.read_text()) if p.exists() else {}


def _kb_corrected_disagreement(c) -> dict | None:
    """Cross-family auditor vs the KB-corrected CRITICAL items (rule A1 drug starts): n judged, n disagreeing (EDA recount)."""
    r = ((((c.eda.get("label_quality") or {}).get("audit") or {}).get("recount") or {}).get("critical_by_cue") or {})
    v = r.get("KB-corrected to CRITICAL") or {}
    return {"n": v["n"], "disagree": v["disagree"]} if v.get("n") else None


def _facts_kept_false_notes() -> tuple:
    """v2: (kept notes with checks.facts_kept == False, kept notes) from data/synthetic/v1/notes_final.jsonl.
    facts_kept = every number of the planned item content survives in the written sentence (gen/parse_validate.py; a
    recorded soft check, not a gate). A missing number lowers factual fidelity to the scenario; it does not by itself make
    the statement's label wrong (the label attaches to the sentence that was written)."""
    p = ROOT / "data" / "synthetic" / "v1" / "notes_final.jsonl"
    if not p.exists():
        return None, None
    bad = kept = 0
    with open(p, encoding="utf-8") as f:
        for line in f:
            r = json.loads(line)
            if r.get("final_status") != "keep":
                continue
            kept += 1
            bad += not (r.get("checks") or {}).get("facts_kept", True)
    return bad, kept


def _kb_items_relabelled() -> int:
    p = ROOT / "configs" / "kb" / "corrections_v1.jsonl"
    return sum(json.loads(l)["action"].startswith("relabel") for l in open(p)) if p.exists() else 0


def eda_slides(d, c):
    e = c.eda
    # ---------------- EDA 1: sanity & label quality
    s = d.content_slide("EDA 1 — sanity and label quality", "Can the labels be trusted? Left: every planned note. Right: code checks, "
                        "a cross-family audit, reviews by the labelling LLM (Claude Opus 5.5)", SEC3)
    _fig(d, s, EFIG / "slides" / "s_funnel.png", 0.65, 1.72, h=3.72)
    sc = _g(e, "sanity", "stage_counts", default=[]) or []
    planned, kept = sum(r.get("planned", 0) for r in sc), sum(r.get("kept", 0) for r in sc)
    q = [r for r in sc if r.get("split") == "test_ood_generator"]
    q_share = sum(r.get("kept", 0) for r in q) / max(1, sum(r.get("planned", 0) for r in q)) if q else None
    src_counts = _label_sources()
    qa0 = jload_qa()
    lines_ = []
    if planned:
        lines_.append([{"t": "Funnel: ", "bold": True, "color": D.NAVY},
                       {"t": f"kept {kept:,} of {planned:,} planned notes; lost "
                             + (f"{fin0.get('excluded:validation', 0)} in validation (≤ 3 attempts), "
                                f"{fin0.get('excluded:kb_correction:P4', 0) + fin0.get('excluded:kb_correction:P8', 0)} to KB corrections, "
                                f"{fin0.get('excluded:unplanted_critical', 0)} in the audit"
                                if (fin0 := c.final.get("overall", {})) else f"{planned - kept:,}")
                             + f"; held-out writer keeps {_pct(q_share)}."}])
    if src_counts:
        tot = sum(src_counts.values())
        name = {"planted": "planted", "section_rule": "section rule", "default": "default OTHER", "audit": "LLM audit",
                "kb_correction_v1": "KB fix"}
        lines_.append([{"t": "Label sources: ", "bold": True, "color": D.NAVY},
                       {"t": " · ".join(f"{name.get(k, k)} {100 * v / tot:.1f}%" for k, v in
                                        sorted(src_counts.items(), key=lambda x: -x[1]))}])
    if qa0.get("errors_by_source"):
        pl = (qa0["errors_by_source"].get("planted") or {}).get("errors", 0)
        lines_.append([{"t": "Learned → changed: ", "bold": True, "color": D.NAVY},
                       {"t": (f"all {qa0['dataset_label_errors']} confirmed label errors (of {qa0.get('disagreements_binary')} blind "
                              "disagreements) lie outside the planted labels "
                              f"(planted: 0/{qa0.get('planted_items', 0)} wrong)" if pl == 0 else
                              f"{qa0['dataset_label_errors']} label errors found, {pl} of them on planted labels")
                             + " → data v2 audits unplanted advice more strictly."}])
    if lines_:
        d.text(s, 0.65, 5.5, 5.6, 1.45, lines_, size=11, color=D.SLATE, space_after=2)
    items = _g(e, "label_quality", "items", "kept_notes", default={}) or {}
    n_it = sum(v.get("n_items", 0) for v in items.values())
    wavg = lambda f: sum(f(v) * v.get("n_items", 0) for v in items.values()) / n_it if n_it else None  # noqa: E731
    exact = [wavg(lambda v: v["match"].get("exact", 0) + v["match"].get("normalized", 0))] if n_it else []
    char_exact = wavg(lambda v: v["match"].get("exact", 0)) if n_it else None
    near = [wavg(lambda v: v["match"].get("near_verbatim", 0))] if n_it else []
    facts = [wavg(lambda v: v.get("facts_kept_item_share") or 0)] if n_it else []
    ag = _g(e, "label_quality", "real_agreement", default={}) or {}
    fin = c.final.get("overall", {})
    kb_ex = sum(v for k, v in fin.items() if k.startswith("excluded:kb_correction")) if fin else "—"
    qa = {}
    qp = ROOT / "reviews" / "testing_agents" / "qa_synthetic_review_summary.json"
    if qp.exists():
        qa = json.loads(qp.read_text())
    qci = qa.get("label_error_rate_ci95") or [None, None]
    cards = [
        (_pct(exact[0]) if exact else "—", "planted items verbatim (code check, spacing ignored)",
         f"of {n_it:,} items ({_pct(char_exact)} character-exact; ≥ 0.88 similar: {_pct(near[0], 1) if near else '—'}) · "
         f"every number kept: {_pct(facts[0], 1) if facts else '—'}"
         + (f" ({fk[0]} notes lose ≥ 1)" if (fk := _facts_kept_false_notes())[0] is not None else "")),
        (_pct(1 - fin["audit_binary_disagreement_items"] / fin["audit_planted_items_judged"], 1) if fin.get("audit_planted_items_judged") else "—",
         "labels confirmed by the cross-family audit",
         (f"disagrees on {_pct(fin.get('audit_binary_disagreement_items:critical', 0) / max(1, fin.get('audit_planted_items_judged:critical', 0)), 1)}"
          f" of critical items (flagged, not removed)"
          + (f" — on {kbd['disagree']}/{kbd['n']} ({_pct(kbd['disagree'] / max(1, kbd['n']))}) of the KB-corrected ones (rule A1)"
             if (kbd := _kb_corrected_disagreement(c)) else ""))
         if fin else "—"),
        (f"{_kb_relabelled_final():,}" if _kb_relabelled_final() is not None else "—",
         "statements relabelled by the KB fix",
         (f"{fin['kb_relabelled_statements']:,} before audit repair; " if fin.get("kb_relabelled_statements") else "")
         + f"from {_kb_items_relabelled()} KB items (mostly drug starts); {kb_ex} notes excluded"
         + (f" ({fin.get('excluded:kb_correction:P4', 0)} contradictory, {fin.get('excluded:kb_correction:P8', 0)} unsafe)"
            if fin.get("excluded:kb_correction:P8") else "")),
        (_pct(qa.get("label_error_rate"), 1) if qa.get("label_error_rate") is not None else "—", "binary label error: LLM-QA estimate",
         (f"[{_pct(qci[0], 1)}–{_pct(qci[1], 1)}]; six-class {_pct(qa.get('type_error_rate'), 1)} · "
          f"{qa.get('disagreements_binary', 0)}/{qa.get('n_statements_blind', 0):,} blind disagreements, adjudicated by the same LLM · "
          "not human-verified"
          if qa.get("n_statements_blind") else "60 final notes, reviewers blind to labels")),
        ((f"{hc['kappa_hs']:.2f}", "real notes: κ blind human vs silver (critical vs not)",
          f"{hc['n_raters']} raters, {hc['n_notes']} notes" + (f"; human vs human κ {hc['kappa_hh']:.2f}" if hc.get('kappa_hh') is not None else "")
          + f"; LLM A vs B {ag.get('kappa_binary_critical', c.agree.get('kappa_binary_critical', 0)):.2f}") if (hc := _human_check()) else
         (f"{ag.get('kappa_binary_critical', c.agree.get('kappa_binary_critical', 0)):.2f}" if (ag or c.agree) else "—",
          "real notes: κ LLM A vs B (critical vs not)", "same model → self-consistency; blind human check pending")),
    ]
    for i, (big, lab, sub) in enumerate(cards):
        y = 1.75 + i * 1.04
        d.rect(s, 6.35, y, 6.3, 0.94, fill=D.PANEL if i % 2 == 0 else D.PANEL_TEAL)
        d.text(s, 6.5, y + 0.12, 1.55, 0.6, big, size=22, bold=True, color=D.TEAL, anchor="m")
        d.text(s, 8.05, y + 0.1, 4.5, 0.35, lab, size=12.5, bold=True, color=D.NAVY)
        d.text(s, 8.05, y + 0.44, 4.55, 0.48, sub, size=11.5, color=D.SLATE)
    au = _g(e, "label_quality", "audit", default={}) or {}
    jd = au.get("critical_disagreement_judged_as") or {}
    audit_note = (f" Of the {fin.get('audit_binary_disagreement_items:critical', 0)} critical-item disagreements, "
                  f"{au.get('critical_disagreements_on_kb_corrected')} are on items the KB correction relabelled CRITICAL (rule A1: drugs "
                  "started in hospital that continue at home); across all of them the auditor's labels were " +
                  ", ".join(f"{D.LABEL_NAMES.get(k, k)} {v}" for k, v in sorted(jd.items(), key=lambda x: -x[1])) +
                  (f". The blind review found {qa['audit_flagged_dataset_errors']} of the {qa['audit_flagged_statements']} disputed labels "
                   "in its sample wrong (decisions D23, D24)." if qa.get("audit_flagged_statements") else ".")) if au.get(
        "critical_disagreements_on_kb_corrected") is not None else ""
    fk_bad, fk_kept = _facts_kept_false_notes()
    d.notes(s, "Sanity: no missing fields, no duplicate notes; failures are paraphrased items / broken format and are regenerated (≤3 attempts). "
               "Label quality: labels attach to the exact sentence the generator wrote; the audit removes unplanted recommendations." + audit_note
            + " v2 — what these numbers do and do not show: the QA sample (60 notes, 1,948 statements) was labelled blind by two "
              "LLM-agent reviewers (Claude Opus 5.5, 30 notes each) and adjudicated by the same agents after seeing the key, so "
              f"{_pct(qa.get('label_error_rate'), 2)} (binary) and {_pct(qa.get('type_error_rate'), 1)} (six categories) are LLM-based "
              "estimates of label consistency, not independently established accuracy. Separate dimensions: clinical realism "
              f"(rated {qa.get('realism_mean', 0):.2f}/5; clinical errors in {qa.get('clinical_error_notes')}/{qa.get('n_notes')} notes, "
              f"contradictions in {qa.get('contradiction_notes')}/{qa.get('n_notes')}); factual consistency with the planned scenario "
              f"(facts_kept: {fk_bad} of {fk_kept} kept notes drop or garble at least one planned number — a recorded check, not a "
              "gate; the label is attached to the sentence actually written, so a missing number does not by itself make the label "
              "wrong); human verification: pending. Claude Opus 5.5 also wrote the KB, audited it, labelled the real notes and "
              "categorised the errors, so these checks are not independent of the data they check. The synthetic data are for "
              "research on recommendation extraction, not clinical use.")
    # ---------------- EDA 2: realism & balance
    rd = lambda *k: _g(e, *k)  # noqa: E731
    L = rd("realism", "length") or {}
    rmed, smed = _g(L, "real (80 annotated)", "median"), _g(L, "synthetic", "median")
    c2 = rd("realism", "c2st", "note_tfidf_vs_real80", "auc")
    cbs = rd("bias_balance", "class_balance", "synthetic", "overall", "share")
    cbr = rd("bias_balance", "class_balance", "real", "real_dev", "share")
    ipc = rd("bias_balance", "inpatient_plan_per_critical") or {}
    ratio = (ipc["real_dev"] / ipc["synthetic"]) if ipc.get("real_dev") and ipc.get("synthetic") else None
    s = d.content_slide("EDA 2 — realism and balance: where synthetic differs",
                        f"Synthetic notes are shorter, easy to tell apart, and have {ratio:.0f}× fewer in-hospital plans per critical "
                        "statement than real dev notes" if ratio else "Note length (left) and class balance (right); decisions from real dev",
                        SEC3)
    bal = EFIG / "slides" / "s_balance.png"
    half = EFIG / "slides" / "s_note_length_half.png"
    if bal.exists() and half.exists():
        _fig(d, s, half, 0.65, 1.75, w=6.0)
        _fig(d, s, bal, 6.85, 1.75, w=5.8)
        by = 4.4
    else:  # interim: the full-width length figure at native size; the balance numbers are in the box
        _fig(d, s, EFIG / "slides" / "s_note_length.png", 0.65, 1.72, w=8.2)
        d.rect(s, 9.05, 1.75, 3.6, 3.1, fill=D.PANEL)
        d.text(s, 9.2, 1.82, 3.3, 0.3, "BALANCE (STATEMENTS)", size=11, bold=True, color=D.TEAL)
        d.bullets(s, 9.2, 2.15, 3.35, 2.65, [
            (f"{_pct(cbs, 1)} ", "of synthetic statements are CRITICAL"),
            (f"{_pct(cbr, 1)} ", "in real dev notes"),
            (f"{_f(ipc.get('synthetic'))} vs {_f(ipc.get('real_dev'))} ", "in-hospital plans per critical statement (synthetic vs real dev)")],
            size=12, gap=4)
        by = 5.0
    qa = jload_qa()
    _findings_box(d, s, by + 0.05, 6.9 - by, [
        ("Realism: ", f"synthetic notes are shorter (median {round(smed) if smed else '—'} vs {round(rmed) if rmed else '—'} words); a "
                      f"classifier trained to tell real from synthetic notes reaches AUC {_f(c2)} (0.5 = cannot tell them apart)"
                      + (f"; LLM-agent reviewers rate realism {qa['realism_mean']:.2f}/5, with clinical gaps or errors in "
                         f"{qa['clinical_error_notes']}/{qa['n_notes']} notes and contradictions in {qa['contradiction_notes']}/"
                         f"{qa['n_notes']}." if qa.get("realism_mean") is not None else ".")),
        ("Variability: ", _variability_line(e)),
        ("Balance: ", f"CRITICAL is {_pct(cbs, 1)} of synthetic statements vs {_pct(cbr, 1)} in real dev; in-hospital plans per critical "
                      f"statement: {_f(ipc.get('synthetic'))} synthetic vs {_f(ipc.get('real_dev'))} real dev."),
        ("Changed now → next: ", "class-weighted loss and real-dev thresholds now; data v2: longer notes with full sections and "
                                 "standard care, 2–3 in-hospital look-alikes per critical item, stricter audit, realism tracked per version.")],
        size=12)
    pur = rd("realism", "embedding", "neighbour_purity", "real")
    d.notes(s, "Changed now: class-weighted loss; thresholds for real evaluation from real dev; synthetic test scores are not taken "
               "as evidence of real performance. "
               "C2ST = classifier two-sample test (TF-IDF + logistic regression, 5-fold CV; AUC 0.5 = indistinguishable). "
               f"Embedding check: {_pct(pur)} of a real note's nearest neighbours are real notes. Lengths over all 80 real notes are "
               "descriptive; the balance numbers that drive data v2 come from real dev only.")
    # ---------------- EDA 3: shortcuts & leakage
    s = d.content_slide("EDA 3 — disjoint archetypes; timing words are a shortcut", "Can a model cheat? Explicit timing words in "
                        "CRITICAL vs in-hospital statements (left) and split-overlap checks (right).", SEC3)
    _fig(d, s, EFIG / "slides" / "s_cue_words.png", 0.65, 1.72, w=8.2)
    cw = rd("leakage", "cue_words") or {}
    sy, rv = cw.get("synthetic", {}), cw.get("real_dev", {})
    so = rd("leakage", "split_overlaps") or {}
    arch = so.get("archetype_overlaps", {}) or {}
    n_arch = sum(v for k, v in arch.items() if k != "test_id|test_ood_generator")
    kbo = _g(so, "kb_content_overlap_with_train", "dev", "share")
    sh = rd("leakage", "shared_statements") or {}
    from_train = {k.split("->")[1]: v for k, v in sh.items() if isinstance(v, dict) and k.startswith("train->")}
    crit_shared = sum((v or {}).get("exact_critical_n", 0) for v in from_train.values())  # dev/test statements that repeat train
    syn_ds = c.ds.get("synthetic", {}) or {}
    crit_den = sum((syn_ds.get(sp) or {}).get("critical", 0) for sp in from_train)
    pr = _g(rd("leakage", "shortcut_probes") or {}, "results", "section only", default={}) or {}
    d.rect(s, 9.05, 1.75, 3.6, 3.15, fill=D.PANEL)
    d.text(s, 9.2, 1.82, 3.3, 0.3, "LEAKAGE CHECKS", size=11, bold=True, color=D.TEAL)
    d.bullets(s, 9.2, 2.12, 3.35, 2.75, [
        (f"{n_arch} ", "archetypes shared between train / dev / test (the held-out generator writes the test archetypes by design)"),
        (f"{crit_shared}" + (f" ({_pct(crit_shared / crit_den, 1)})" if crit_den else "") + " ",
         "CRITICAL statements in dev/test repeat a train sentence verbatim — generic advice such as 'Avoid NSAIDs'"
         + _shared_recall_txt()),
        (f"{_pct(kbo, 1)} ", f"of dev items ({_g(so, 'kb_content_overlap_with_train', 'dev', 'shared_with_train', default='—')}; "
                             f"{_g(so, 'kb_content_overlap_with_train', 'dev', 'critical_shared', default='—')} critical) reuse a train KB "
                             "string — real notes unaffected"),
        ("Section alone: ", f"AUC {_f(_g(pr, 'synthetic dev', 'auc'))} synthetic / {_f(_g(pr, 'real dev', 'auc'))} real dev — a real "
                            "cue, not an artefact; it cannot separate in-hospital plans in the same section")], size=11, gap=3)
    _findings_box(d, s, 5.05, 1.9, [
        ("Learned: ", f"timing words are over-used: post-discharge cue in {_pct(sy.get('post_discharge_cue_share_of_critical'))} of synthetic "
                      f"CRITICAL vs {_pct(rv.get('post_discharge_cue_share_of_critical'))} real dev"
                      + (f" ({_pct(ra0)} over all 80 real notes)" if (ra0 := (cw.get("real") or {}).get("post_discharge_cue_share_of_critical"))
                         is not None else "") + "; in-hospital cue in "
                      f"{_pct(sy.get('inpatient_cue_share_of_inpatient_plan'))} of synthetic in-hospital plans vs "
                      f"{_pct(rv.get('inpatient_cue_share_of_inpatient_plan'))} real dev"
                      + (f" ({_pct(ra.get('inpatient_cue_share_of_inpatient_plan'))} over all 80 real notes)."
                         if (ra := cw.get("real") or {}).get("inpatient_cue_share_of_inpatient_plan") is not None else ".")),
        ("Why: ", f"in-hospital cues appear even when the sampler did not ask for one ({_pct(sy.get('inpatient_cue_detected_when_not_planned'))} "
                  "of unplanned cases) — from KB wording ('telemetry overnight') and our own generator prompt, which asks for in-hospital "
                  "scope shown by words like 'tomorrow' or 'this afternoon'."),
        ("Next (data v2): ", "rewrite in-hospital look-alikes as inherently in-hospital actions; remove the cue words from the generator "
                             "prompt (keep IV route, telemetry, trending labs); acceptance check = cue rate on dev ≈ real dev.")])
    d.notes(s, "Cue rates: share of statements of that label containing 'after discharge'/'outpatient' (post-discharge cue) or "
               "'while inpatient'/'prior to discharge'/'tomorrow'/'tonight' (in-hospital cue). Planned = the sampler asked the generator "
               "for an explicit cue. Probe = logistic regression on one feature family at a time (reports/eda/EDA_report.html); "
               "the section feature is strong in both data sets, but R1 shows it flags most in-hospital plans in the same section.")


PRED = ROOT / "results" / "predictions"

SYS_SHORT = {  # main-table / takeaway names; the threshold rule is stated once in the footnote
    "majority": "Majority class (never critical)",
    "rules_section": "R1: plan-section rule",
    "rules_section_cues@realdev": "R2: section + cue rule",
    "tfidf_lr@realdev": "TF-IDF + logistic regr.",
    "tfidf_lr_no_distractors@realdev": "TF-IDF + LR, no look-alikes",
    "bioclinicalbert@realdev": "Bio_ClinicalBERT (110M)",
    "bioclinicalbert_no_distractors@realdev": "BERT, no look-alikes",
    "qwen2.5-1.5b_lora@realdev": "Qwen-1.5B + LoRA",
    "qwen2.5-1.5b_yesno_zero@realdev": "Qwen-1.5B zero-shot yes/no",
    "llm_llama70b_zero": "Llama-70B zero-shot",
    "llm_llama70b_few": "Llama-70B few-shot",
    "llm_gptoss120b_zero": "gpt-oss-120B zero-shot",
    "llm_llama70b_rules_zero": "Llama-70B + our rules",
    "llm_qwen2.5-1.5b_zero": "Qwen-1.5B zero-shot (JSON)",
    "llm_qwen2.5-1.5b_few": "Qwen-1.5B few-shot (JSON)",
}
def display_name(k: str) -> str:
    """Display name of a system key; extra training seeds read e.g. 'Bio_ClinicalBERT (110M) seed 14'."""
    m = re.fullmatch(r"(.+)_s(\d+)(@realdev)?", k)
    if m and (m.group(1) + (m.group(3) or "")) in SYS_SHORT:
        return f"{SYS_SHORT[m.group(1) + (m.group(3) or '')]} seed {m.group(2)}"
    return SYS_SHORT.get(k, DISPLAY.get(k, k))


SYS_TINY = {"rules_section": "R1", "rules_section_cues@realdev": "R2", "tfidf_lr@realdev": "TF-IDF", "bioclinicalbert@realdev": "BERT",
            "qwen2.5-1.5b_lora@realdev": "Qwen + LoRA", "qwen2.5-1.5b_yesno_zero@realdev": "Qwen yes/no zero-shot",
            "llm_llama70b_zero": "Llama-70B", "llm_llama70b_few": "Llama-70B few-shot", "llm_gptoss120b_zero": "gpt-oss",
            "llm_llama70b_rules_zero": "Llama-70B + rules"}
TRAINED = ("tfidf_lr@realdev", "bioclinicalbert@realdev", "qwen2.5-1.5b_lora@realdev")
PROMPTED = ("llm_llama70b_zero", "llm_llama70b_few", "llm_gptoss120b_zero", "llm_llama70b_rules_zero")
TYPE_SPOKEN = {"INPATIENT_PLAN": "in-hospital plans", "DONE_INPATIENT": "treatments already given", "RULED_OUT": "ruled-out diagnoses",
               "HISTORY": "history statements", "OTHER": "other statements"}
REAL_ONLY = {"llm_gptoss120b_zero", "llm_llama70b_rules_zero"}  # scored on real notes only (gpt-oss wrote training notes)


SEED_OF = {"bioclinicalbert@realdev": 13, "bioclinicalbert_s14@realdev": 14, "bioclinicalbert_s15@realdev": 15}  # 13 = main run
SEED_KEYS = tuple(SEED_OF)
LORA_SEED_OF = {"qwen2.5-1.5b_lora@realdev": 13, "qwen2.5-1.5b_lora_s14@realdev": 14, "qwen2.5-1.5b_lora_s15@realdev": 15}
LORA_SEED_KEYS = tuple(LORA_SEED_OF)


def _seed_stats(c, metric="f2", keys=SEED_KEYS) -> dict | None:
    """Real-test metric of the BERT seeds that exist (robustness; the pre-registered decision stays on seed 13)."""
    vals = [v for k in keys if (v := c.m(k, "real_test", metric)) is not None]
    if len(vals) < 2:
        return None
    mean = sum(vals) / len(vals)
    sd = (sum((x - mean) ** 2 for x in vals) / (len(vals) - 1)) ** 0.5
    return {"n": len(vals), "mean": mean, "sd": sd, "values": vals}


def _seed_deltas(c, keys=SEED_KEYS, against: str = "llm_llama70b_zero") -> list:
    """ΔF2 (seed s − `against`) on real test for every seed that has a paired comparison (BERT vs Llama by default)."""
    cp = ROOT / "results" / "metrics" / "comparisons_real_test.json"
    cmp_ = json.loads(cp.read_text()) if cp.exists() else {}
    out = []
    for k in keys:
        r = cmp_.get(f"{k}:{against}")
        if r and r.get("delta_f2"):
            out.append((k, r["delta_f2"]["value"], r["delta_f2"]["ci95"]))
    return out


def _seed_hold(c, which: str = "bert") -> dict | None:
    """Robustness of a primary across seeds: in how many seeds the 95% interval excludes 0 in the direction of the registered
    seed-13 result. which = "bert" (BERT − Llama-70B) or "lora" (LoRA − the same Qwen zero-shot)."""
    keys = SEED_KEYS if which == "bert" else LORA_SEED_KEYS
    sd = (_seed_deltas(c) if which == "bert" else _seed_deltas(c, LORA_SEED_KEYS, "qwen2.5-1.5b_yesno_zero@realdev"))
    base = next((v for k, v, _ in sd if k == keys[0]), None)  # the registered seed-13 comparison
    if len(sd) < 2 or base is None:
        return None
    sign = 1 if base > 0 else -1
    k = sum(1 for _, _, ci in sd if (ci[0] > 0 if sign > 0 else ci[1] < 0))
    return {"k": k, "n": len(sd), "same_sign": sum(1 for _, v, _ in sd if v * sign > 0), "values": [v for _, v, _ in sd]}


def _seed_hold_text(c, which: str = "bert", short: bool = False) -> str:
    """'clear in 2 of 3 seeds' (short: '2/3 seeds') when not every seed's interval excludes 0; '' when all do or seeds are missing."""
    h = _seed_hold(c, which)
    if not h or h["k"] == h["n"]:
        return ""
    return f"{h['k']}/{h['n']} seeds" if short else f"clear in {h['k']} of {h['n']} seeds"


def _best(c, keys, split="real_test", metric="f2"):
    """(key, value) of the best system by `metric` among those that HAVE a value; (None, None) otherwise."""
    have = [(k, v) for k in keys if (v := c.m(k, split, metric)) is not None]
    return max(have, key=lambda x: x[1]) if have else (None, None)


def _ncrit(c, split):
    for k, v in c.metrics.items():
        n = ((v.get("splits", {}) or {}).get(split) or {}).get("n_critical")
        if n:
            return n
    return None


PRIMARY_SYSTEMS = ("qwen2.5-1.5b_lora@realdev", "qwen2.5-1.5b_yesno_zero@realdev", "bioclinicalbert@realdev", "llm_llama70b_zero")


def _ci(c, k, metric, split="real_test"):
    return ((((c.metrics.get(k, {}) or {}).get("splits", {}) or {}).get(split, {}) or {}).get("ci95", {}) or {}).get(metric)


def _vci(c, k, metric, split="real_test") -> str:
    v, ci = c.m(k, split, metric), _ci(c, k, metric, split)
    return "—" if v is None else (f"{v:.2f} [{ci[0]:.2f}–{ci[1]:.2f}]" if ci else f"{v:.2f}")


def _results_rows(c, models, names=None):
    names = names or SYS_SHORT
    hdr = ["System"]
    for sp in ("test_id", "test_ood_generator", "test_ood_specialty"):
        n = _ncrit(c, f"{sp}@llm60") or _ncrit(c, sp)
        hdr.append(f"{D.SPLIT_SHORT[sp]}\nR / P" + (f" · n = {n}" if n else ""))
    n = _ncrit(c, "real_test")
    hdr += [f"Real test F2 [95% CI]" + (f"\nn = {n} critical" if n else ""), "Real\nR / P", "Notes fully\ncaptured", "FP / note"]
    rows, prim = [hdr], []
    for k in models:
        mk = k.split("@")[0]
        if k not in c.metrics and mk not in c.metrics:
            continue

        def rp(sp, key=k):
            if key in REAL_ONLY:
                return "n/a"
            for spx in (f"{sp}@llm60", sp):  # common 60-note subset first: every system on the same notes
                for kk in (key, mk):
                    r, p = c.m(kk, spx, "recall"), c.m(kk, spx, "precision")
                    if r is not None:
                        return f"{r:.2f} / " + ("—" if c.m(kk, spx, "n_pred_critical") == 0 else _f(p))
            return "—"
        rows.append([("★ " if k in PRIMARY_SYSTEMS else "") + names.get(k, DISPLAY.get(k, k)), rp("test_id"), rp("test_ood_generator"),
                     rp("test_ood_specialty"), {"t": _vci(c, k, "f2"), "bold": True},
                     f"{_f(c.m(k, 'real_test', 'recall'))} / "
                     + ("—" if c.m(k, "real_test", "n_pred_critical") == 0 else _f(c.m(k, "real_test", "precision"))),
                     _pct(c.m(k, "real_test", "note_complete_capture")), _f(c.m(k, "real_test", "fp_per_note"), 1)])
        if k in PRIMARY_SYSTEMS:
            prim.append(len(rows) - 1)
    return rows, prim


RES_COLW = [2.75, 1.2, 1.3, 1.35, 1.75, 1.2, 1.15, 0.9]
FOOT = ("★ = in a pre-registered primary comparison (shaded) · R / P = recall / precision of CRITICAL · fully captured = every "
        "critical statement of the note found{cap_n} · FP / note = false alarms per note (any non-critical type, incl. OTHER) · held-out writer: family unseen by "
        "BERT and TF-IDF, not by the Qwen models · real: thresholds from the 20 real dev notes, silver labels from one LLM")


def _notes_with_critical(split: str = "real_test") -> int | None:
    """Notes of a real split with at least one CRITICAL statement (the denominator of 'notes fully captured')."""
    f = ROOT / "data" / "processed" / "real_statements_silver.jsonl"
    if not f.exists():
        return None
    notes = {r["note_id"] for r in map(json.loads, open(f)) if r.get("split") == split and r.get("binary")}
    return len(notes) or None


def _chance_prauc(c, split: str = "real_test") -> float:
    """PR-AUC of a random ranking = the share of critical statements in the split."""
    m = next(iter(c.metrics.values()), {})
    sp = ((m.get("splits") or {}).get(split)) or {}
    return (sp.get("n_critical") or 0) / max(1, sp.get("n_statements") or 1)


def _calib() -> dict:
    p = ROOT / "results" / "metrics" / "calibration_dev.json"
    return json.loads(p.read_text()) if p.exists() else {}


def _bert_calib_text() -> str:
    """BERT's off-domain over-confidence in numbers (dev data only; results/metrics/calibration_dev.json)."""
    b = (_calib().get("systems") or {}).get("bioclinicalbert") or {}
    sy, rd = b.get("synthetic_dev") or {}, b.get("real_dev") or {}
    if None in (sy.get("median_critical"), rd.get("median_critical"), rd.get("threshold")):
        return ""
    return (f"a real critical statement scores a median P = {rd['median_critical']:.3f} (synthetic dev {sy['median_critical']:.4f}), "
            f"so its real-dev threshold is {_sc(rd['threshold'])}")


def parse_fail_notes(system: str, split: str = "real_test") -> tuple[int, int] | None:
    """(notes whose LLM reply could not be parsed, notes) on one split, from the prediction file's parse_failed flags."""
    p = PRED / system / f"{split}.jsonl"
    if not p.exists():
        return None
    notes: dict = {}
    for line in open(p):
        r = json.loads(line)
        notes[r["note_id"]] = notes.get(r["note_id"], False) or bool(r.get("parse_failed"))
    return sum(notes.values()), len(notes)


def _llm_failures(c, keys) -> str:
    """Real-test notes with an unparseable LLM reply (scored 'not critical'), e.g. 'Qwen-1.5B zero-shot (JSON) 11/60 notes'."""
    out = []
    for k in keys:
        pf = parse_fail_notes(k)
        if pf and pf[0]:
            out.append(f"{SYS_TINY.get(k) or SYS_SHORT.get(k, k)} {pf[0]}/{pf[1]} notes")
    return "; ".join(out)


def _seed_text(c) -> str:
    """Seed robustness of the two trained primaries (say which comparison the seeds cover)."""
    b, l_ = _seed_stats(c), _seed_stats(c, keys=LORA_SEED_KEYS)
    parts = [f"BERT over {b['n']} seeds: F2 {b['mean']:.2f} ± {b['sd']:.2f}" if b else "",
             f"LoRA over {l_['n']} seeds: F2 {l_['mean']:.2f} ± {l_['sd']:.2f}" if l_ else ("LoRA (primary #1): one seed so far" if b else "")]
    parts = [x for x in parts if x]
    return (" " + "; ".join(parts) + ".") if parts else ""


def _results_title(c) -> str:
    syn = [c.m(k, "test_id@llm60", "f2") or c.m(k, "test_id", "f2") for k in ("bioclinicalbert", "qwen2.5-1.5b_lora")]
    real = [c.m(k, "real_test", "f2") for k in ("bioclinicalbert@realdev", "qwen2.5-1.5b_lora@realdev")]
    if None in syn + real:
        return "Results: the key systems on the same splits"
    rng = lambda xs: f"{min(xs):.2f}" if f"{min(xs):.2f}" == f"{max(xs):.2f}" else f"{min(xs):.2f}–{max(xs):.2f}"  # noqa: E731
    return f"BERT and LoRA: synthetic F2 {rng(syn)}, real {rng(real)}"


def s_results_table(d, c):
    dev_best = _best(c, PROMPTED, split="real_dev")[0]  # the prompted LLM is chosen on real DEV, never on test
    llms = ["llm_llama70b_zero"] + ([dev_best] if dev_best and dev_best != "llm_llama70b_zero" else [])
    models = ["rules_section", "rules_section_cues@realdev", *llms, "qwen2.5-1.5b_yesno_zero@realdev",
              "qwen2.5-1.5b_lora@realdev", "bioclinicalbert@realdev"]
    if len(models) < 7:  # at most 7 rows on the main slide; TF-IDF stays in the backup when a second LLM row is needed
        models.insert(-1, "tfidf_lr@realdev")
    rows, prim = _results_rows(c, models)
    s = d.content_slide(_results_title(c), "Primary metric: F2 of CRITICAL on the 60 real test notes (recall-weighted), with 95% "
                        "note-level bootstrap CIs", SEC5)
    if len(rows) == 1:
        rows.append(["[pending results]"] + [""] * 7)
    d.table(s, 0.65, 1.72, 12.0, rows, col_w=RES_COLW, font=11.5, row_h=0.4, header_h=0.6, bold_first_col=True,
            highlight_rows=tuple(prim), align=["l"] + ["c"] * 7)
    y = 1.72 + 0.6 + 0.4 * (len(rows) - 1) + 0.06
    rr, rp_ = c.m("rules_section", "real_test", "recall"), c.m("rules_section", "real_test", "precision")
    br, bp = c.m("bioclinicalbert@realdev", "real_test", "recall"), c.m("bioclinicalbert@realdev", "real_test", "precision")
    bs = c.m("bioclinicalbert", "test_id@llm60", "recall") or c.m("bioclinicalbert", "test_id", "recall")
    paras = []
    sf = [c.m(k, "test_id@llm60", "f2") or c.m(k, "test_id", "f2") for k in ("bioclinicalbert", "qwen2.5-1.5b_lora")]
    if None not in (rr, rp_, br, bp, bs):
        paras.append([{"t": "Synthetic → real: ", "bold": True, "color": D.NAVY},
                      {"t": f"BERT finds {100 * bs:.0f}% of critical statements on the synthetic test"
                            + (f" (F2 {sf[0]:.2f}; LoRA {sf[1]:.2f})" if None not in sf else "")
                            + f" but {100 * br:.0f}% on real notes, at {100 * bp:.0f}% precision; the plan-section rule R1 finds "
                            f"{100 * rr:.0f}% at {100 * rp_:.0f}%. The gap is not domain shift alone: label provenance (planted vs "
                            "LLM silver), prevalence, note style and the threshold source also differ."}])
    if paras and _bert_calib_text():
        paras[-1].append({"t": " BERT is over-confident off-domain (real-dev threshold "
                               f"{_sc((((_calib().get('systems') or {}).get('bioclinicalbert') or {}).get('real_dev') or {}).get('threshold'))}"
                               "; ranking and seed means: backup)."})
    if paras:
        d.text(s, 0.65, y, 12.0, 0.95, paras, size=12)
    ncap = _notes_with_critical()
    foot = FOOT.format(cap_n=f" (of the {ncap} test notes with one)" if ncap else "")
    if any(r[1] == "n/a" for r in rows[1:] if isinstance(r[1], str)):
        foot += " · n/a = real notes only (gpt-oss wrote training notes; the rules prompt is a real-note control)"
    shown = set(models)
    top = _best(c, [k for k in SYS_SHORT if k not in shown and k in c.metrics])
    best_shown = max((c.m(k, "real_test", "f2") or 0) for k in shown)
    if top[0] and top[1] > best_shown:
        foot += (f" · highest real-test F2 of all systems: {SYS_SHORT.get(top[0], top[0])} {top[1]:.2f} "
                 f"(not selected here: lower real-dev F2; backup)")
    fails = _llm_failures(c, llms + ["llm_gptoss120b_zero"])
    foot += "." + (f" Unparseable LLM replies, counted as 'not critical': {fails}." if fails else "")
    d.text(s, 0.65, max(6.35, y + 1.06), 12.0, 0.62, foot, size=11, color=D.SLATE)
    d.notes(s, "Source: results/metrics/*.json (python -m consulttrace.eval.evaluate) and results/metrics/calibration_dev.json "
               "(python -m consulttrace.eval.calibration; dev data only). Majority class ('never critical') has recall 0. "
               "Operating points: max-F2 threshold on dev; '@realdev' systems re-threshold on the 20 real dev notes for the real columns. "
               "Synthetic columns: the same seeded 60-note sample per split (n = critical statements). "
               "The prompted-LLM rows are the pre-registered Llama-3.3-70B zero-shot and, if different, the prompted LLM with the best "
               "F2 on real DEV (never chosen on test). Every prediction file passed the coverage check of evaluate.py.")


def s_results_full(d, c):
    s = d.content_slide("Backup — results of every system", "Same definitions as the main table; adds the generative Qwen prompts, "
                        "both Llama prompts, gpt-oss and the no-look-alike ablations.", "Backup")
    models = ["majority", "rules_section", "rules_section_cues@realdev", "llm_qwen2.5-1.5b_zero", "llm_qwen2.5-1.5b_few",
              "qwen2.5-1.5b_yesno_zero@realdev", "llm_llama70b_zero", "llm_llama70b_few", "llm_llama70b_rules_zero", "llm_gptoss120b_zero",
              "tfidf_lr@realdev",
              "tfidf_lr_no_distractors@realdev", "qwen2.5-1.5b_lora@realdev", "bioclinicalbert@realdev", "bioclinicalbert_no_distractors@realdev"]
    rows, prim = _results_rows(c, models)
    rh = min(0.33, 4.3 / max(1, len(rows) - 1))
    d.table(s, 0.65, 1.68, 12.0, rows, col_w=RES_COLW, font=10.5, row_h=rh, header_h=0.5, bold_first_col=True,
            highlight_rows=tuple(prim), align=["l"] + ["c"] * 7)
    fails = _llm_failures(c, ["llm_qwen2.5-1.5b_zero", "llm_qwen2.5-1.5b_few", "llm_llama70b_zero", "llm_llama70b_few",
                              "llm_gptoss120b_zero", "llm_llama70b_rules_zero"])
    notes_ = []
    if fails:
        notes_.append(f"Unparseable LLM replies (mostly cut at the 200-token cap) scored 'not critical': a lower bound for recall "
                      f"only, not for precision or F2 ({fails}).")
    if "llm_llama70b_few" in c.metrics:
        notes_.append("Llama-70B few-shot: rerun at batch size 2 after two out-of-memory failures.")
    notes_.append("Precision '—' = nothing flagged.")
    if any(r[1] == "n/a" for r in rows[1:] if isinstance(r[1], str)):
        notes_.append("n/a = real notes only.")
    d.text(s, 0.65, 1.68 + 0.5 + rh * (len(rows) - 1) + 0.15, 12.0, 0.5, " · ".join(notes_), size=10.5, color=D.SLATE)
    d.notes(s, "Quote if asked: BERT real F2 " + _vci(c, "bioclinicalbert@realdev", "f2") + "; Llama-70B zero-shot " +
            _vci(c, "llm_llama70b_zero", "f2") + ". Full metrics in results/metrics/ and reports/results/results_tables.md.")


def _rci(g: dict) -> str:
    ci = (g.get("ci95") or {}).get("recall")
    return f"{g['recall']:.2f}" + (f" [{ci[0]:.2f}–{ci[1]:.2f}]" if ci else "")


def _group_line(sp: dict) -> str:
    bg = sp.get("by_group") or {}
    core, other = bg.get("core") or {}, bg.get("other") or {}
    if core.get("recall") is None or other.get("recall") is None:
        return ""
    return (f"; recall {_rci(core)} on training specialties ({core.get('n_critical')} critical) vs {_rci(other)} on "
            f"specialties never modelled ({other.get('n_critical')})")


def _shortcut() -> dict:
    p = ROOT / "results" / "error_analysis" / "shortcut_test_dev.json"
    return json.loads(p.read_text()) if p.exists() else {}


def _shortcut_effects(part: str = "both") -> str:
    """Effect of deleting the timing words beyond deleting other words, per model ("effects"), and the trained-minus-untrained
    difference-in-differences with its interval ("did"), in points."""
    ct = (_shortcut().get("contrasts") or {})
    ev, dd = ct.get("effect_vs_control") or {}, ct.get("did_vs_untrained") or {}
    if not ev:
        return ""
    names = (("bert", "BERT"), ("lora", "LoRA"), ("zero", "untrained Qwen"))
    eff = ", ".join(f"{n} {100 * ev[k]['value']:+.0f}" for k, n in names if k in ev) + " points"
    did = ("trained minus untrained: " + ", ".join(f"{n} {100 * dd[k]['value']:+.0f} [{100 * dd[k]['ci95'][0]:+.0f}, "
                                                   f"{100 * dd[k]['ci95'][1]:+.0f}]" for k, n in names[:2] if k in dd)) if dd else ""
    return {"effects": eff, "did": did}.get(part) or "; ".join(x for x in (eff, did) if x)


def _shortcut_text(short: bool = False) -> str:
    """The dev-only counterfactual: flag rate of synthetic in-hospital plans as written → with the timing words deleted
    (control: the same number of other words deleted), for the trained models and the untrained Qwen reference."""
    m = (_shortcut().get("models") or {})
    tr = [(n, m[k]) for k, n in (("bert", "BERT"), ("lora", "LoRA")) if m.get(k)]
    if not tr:
        return ""
    txt = ", ".join(f"{n} {_pct(v['original']['flag_rate'])} → {_pct(v['no_cue']['flag_rate'])}"
                    + ("" if short or not (v.get("delta_no_cue") or {}).get("ci95") else
                       f" (Δ CI {100 * v['delta_no_cue']['ci95'][0]:+.0f} to {100 * v['delta_no_cue']['ci95'][1]:+.0f} pts)")
                    for n, v in tr)
    txt += "; other words deleted: " + ", ".join(_pct(v["control"]["flag_rate"]) for _, v in tr)
    z = m.get("zero")
    if z:
        txt += (f"; untrained Qwen {_pct(z['original']['flag_rate'])} → {_pct(z['no_cue']['flag_rate'])}"
                + ("" if short else f" (other words: {_pct(z['control']['flag_rate'])})"))
    return txt


def _matched_pair_fp(c) -> list:
    """(type, zero-shot rate, LoRA rate) on real test for the matched Qwen pair."""
    z = (((c.metrics.get("qwen2.5-1.5b_yesno_zero@realdev", {}) or {}).get("splits", {}) or {}).get("real_test") or {}).get("fp_by_type") or {}
    l_ = (((c.metrics.get("qwen2.5-1.5b_lora@realdev", {}) or {}).get("splits", {}) or {}).get("real_test") or {}).get("fp_by_type") or {}
    return [(t, z[t]["rate"], l_[t]["rate"]) for t in ("DONE_INPATIENT", "HISTORY", "INPATIENT_PLAN")
            if (z.get(t) or {}).get("rate") is not None and (l_.get(t) or {}).get("rate") is not None]


def _group_reading(c) -> str:
    """Recall by specialty group for a trained and an untrained model: the same gap -> a property of the notes."""
    def g(k):
        bg = ((((c.metrics.get(k, {}) or {}).get("splits", {}) or {}).get("real_test") or {}).get("by_group") or {})
        a, b = (bg.get("core") or {}).get("recall"), (bg.get("other") or {}).get("recall")
        return (a, b) if None not in (a, b) else None
    b, l_ = g("bioclinicalbert@realdev"), g("llm_llama70b_zero")
    if not b or not l_:
        return ""
    same = (b[0] < b[1]) == (l_[0] < l_[1])
    return (f"recall on training-specialty vs never-modelled-specialty notes: BERT {b[0]:.2f} vs {b[1]:.2f}, untrained Llama-70B "
            f"{l_[0]:.2f} vs {l_[1]:.2f}" + (" — the same gap with no training, so it reflects the notes, not specialty coverage"
                                            if same else ""))


def s_class_group(d, c):
    s = d.content_slide("Per type and per group: where the models fail", "Real test notes. Left: share of each look-alike type wrongly "
                        "flagged as critical (n statements). Right: recall by specialty group.", SEC5)
    _fig(d, s, RFIG / "fig_fp_by_type_real.png", 0.65, 1.75, w=6.5)
    _fig(d, s, RFIG / "fig_by_group_real.png", 7.3, 1.75, w=5.35)
    items, ks = [], []
    ip = {}
    for k in ("bioclinicalbert@realdev", "qwen2.5-1.5b_lora@realdev", "llm_llama70b_zero"):
        sp = ((c.metrics.get(k, {}) or {}).get("splits", {}) or {}).get("real_test")
        if sp:
            ks.append(sp)
            v = (sp.get("fp_by_type") or {}).get("INPATIENT_PLAN") or {}
            if v.get("n"):
                ip[k] = v
    if ip:
        items.append(("In-hospital plans flagged as critical: ", " · ".join(
            f"{SYS_TINY.get(k, k)} {v['fp']}/{v['n']} ({100 * v['rate']:.0f}%)" for k, v in ip.items()) + "."))
    mp = _matched_pair_fp(c)
    if mp:
        items.append(("Matched pair, same Qwen before → after training: ", "false alarms on " + ", ".join(
            f"{TYPE_SPOKEN.get(t, t)} {100 * a:.0f}% → {100 * b:.0f}%" for t, a, b in mp) + "."))
    sc = _shortcut_text(short=True)
    if sc:
        cue = (_g(c.eda, "leakage", "cue_words", "synthetic", "inpatient_cue_share_of_inpatient_plan"),
               _g(c.eda, "leakage", "cue_words", "real_dev", "inpatient_cue_share_of_inpatient_plan"))
        cs = _cue_split_text(c)
        eff, did = _shortcut_effects("effects"), _shortcut_effects("did")
        items.append(("Why — tested on dev: ", "deleting the timing words from synthetic in-hospital plans raises all three tested "
                      "models' flag rates beyond deleting other words (" + (eff or sc) + ")"
                      + (f"; does training amplify it? Unresolved ({did.replace('trained minus untrained: ', 'trained − untrained: ')})"
                         if did else "")
                      + ". Real plans rarely carry them"
                      + (f" ({_pct(cue[0])} synthetic vs {_pct(cue[1])} real dev)" if None not in cue else "")
                      + (f", and real-dev plans are flagged alike with or without them ({cs}): only part of the story."
                         if cs else ".")))
    gr = _group_reading(c)
    if gr:
        ns = [(g.get("n_critical") or 0) for g in ((ks[0].get("by_group") or {}).values() if ks else [])]
        items.append(("By group: ", gr + (f"; {min(ns)}–{max(ns)} critical per group → descriptive only." if ns else ".")))
    if items:
        _findings_box(d, s, 5.03, 1.92, items, title="What the breakdown shows", size=11.5)
    d.notes(s, "Figures: reports/results/figures (python -m consulttrace.report.results_figures). Specialty groups: training "
               "specialties, held-out (infectious disease, psychiatry), other specialties never modelled in the KB. Counterfactual: "
               "results/error_analysis/shortcut_test_dev.json (python -m consulttrace.eval.shortcut_test; synthetic dev only) — "
               + (_shortcut_text() or "pending") + ". The effects are additive (points); on a ratio scale the trained models react "
               "more because they start from low flag rates, so 'whether training amplifies it' is left open. The contrasts use the 71 "
               "edited statements, whose saved scores re-score exactly; the 167 unedited ones re-score within 0.05 of the saved dev "
               "scores (MLX numerics). Recall by CRITICAL subtype: backup.")


SUBTYPE_SPOKEN = {"MED_START": "new drug", "MED_CHANGE": "drug change or stop", "FOLLOW_UP_TEST": "follow-up test",
                  "FOLLOW_UP_VISIT": "follow-up visit / hand-off", "MONITORING": "monitoring", "RESTRICTION": "restriction / advice"}
SUBTYPE_SYSTEMS = ("bioclinicalbert@realdev", "qwen2.5-1.5b_lora@realdev", "qwen2.5-1.5b_yesno_zero@realdev", "llm_llama70b_zero")


def _recall_by_subtype(split: str = "real_test") -> dict:
    gold = [g for v in _silver_by_note().values() for g in v if g["split"] == split and g["binary"]]
    out = {}
    for k in SUBTYPE_SYSTEMS:
        pr = _preds(k, split)
        if not pr:
            continue
        cnt = collections.defaultdict(lambda: [0, 0])
        for g in gold:
            if g["statement_id"] in pr:
                cnt[g.get("subtype") or "?"][1] += 1
                cnt[g.get("subtype") or "?"][0] += int(pr[g["statement_id"]]["pred"])
        out[k] = dict(cnt)
    return out


def s_subtype_backup(d, c):
    s = d.content_slide("Backup — recall by CRITICAL subtype on the real test notes",
                        "k / n statements found; new-drug starts are the largest group (rule A1 decides many of them).", "Backup")
    rbs = _recall_by_subtype()
    if not rbs:
        d.text(s, 0.7, 2.0, 11, 0.5, "[pending: predictions]", size=14, color=D.GREY)
        return
    subs = sorted({t for v in rbs.values() for t in v}, key=lambda t: -max(v.get(t, [0, 0])[1] for v in rbs.values()))
    rows = [["CRITICAL subtype", "n"] + [SYS_TINY.get(k, k) for k in rbs]]
    for t in subs:
        n = max(v.get(t, [0, 0])[1] for v in rbs.values())
        rows.append([SUBTYPE_SPOKEN.get(t, t), str(n)] + [f"{v[t][0]}/{v[t][1]} ({100 * v[t][0] / v[t][1]:.0f}%)" if t in v and v[t][1]
                                                         else "—" for v in rbs.values()])
    d.table(s, 0.65, 1.8, 12.0, rows, col_w=[3.0, 0.8] + [2.05] * len(rbs), font=11.5, row_h=0.5, header_h=0.45,
            bold_first_col=True, align=["l", "c"] + ["c"] * len(rbs))
    big = subs[0] if subs else None
    quote = ""
    if big:
        n = max(v.get(big, [0, 0])[1] for v in rbs.values())
        quote = (f"Quote if asked: {SUBTYPE_SPOKEN.get(big, big)} is the largest subtype ({n} of "
                 f"{sum(max(v.get(t, [0, 0])[1] for v in rbs.values()) for t in subs)}); found by "
                 + ", ".join(f"{SYS_TINY.get(k, k)} {100 * v[big][0] / v[big][1]:.0f}%" for k, v in rbs.items() if big in v and v[big][1])
                 + ". ")
    d.notes(s, quote + "Computed from results/predictions/*/real_test.jsonl and the silver subtypes; descriptive only (small n per subtype).")


def s_pr_backup(d, c):
    s = d.content_slide("Backup — precision vs recall on the real test notes", "Each system at its dev-chosen operating point; "
                        "bars = 95% CI of recall.", "Backup")
    _fig(d, s, RFIG / "fig_real_precision_recall.png", 0.8, 1.75, h=4.7)
    b = _best(c, list(SYS_SHORT))
    if b[0]:
        d.text(s, 0.8, 6.55, 11.8, 0.4, f"Reading: the prompted LLMs sit at higher precision; the trained models and the rules trade precision "
               f"for recall. Highest F2: {SYS_SHORT.get(b[0], b[0])} {b[1]:.2f}.", size=11.5, color=D.DARK)
    d.notes(s, "Quote if asked: " + (f"highest real-test F2 = {b[1]:.2f} ({SYS_SHORT.get(b[0], b[0])})." if b[0] else "results pending."))


def _sc(x) -> str:
    """A probability or threshold with enough digits to be meaningful (0.00012, not 0.00)."""
    if x is None:
        return "—"
    return f"{x:.2f}" if x >= 0.01 else (f"{x:.5f}".rstrip("0") if x >= 1e-5 else f"{x:.0e}")


def _flagged_txt(flagged: list, idx: int) -> str:
    """The LLM's JSON answer, shortened without hiding the statement being discussed."""
    if len(flagged) <= 8:
        return "[" + ", ".join(map(str, flagged)) + "]"
    keep = flagged[:3] + (["…"] if flagged[3:] else [])
    if idx in flagged and idx not in flagged[:3]:
        keep += [idx] + (["…"] if flagged[-1] != idx else [])
    return "[" + ", ".join(map(str, keep)) + f"] ({len(flagged)} numbers)"


def _cut(t: str, n: int) -> str:
    t = (t or "").strip()
    return t if len(t) <= n else t[:n].rstrip() + "…"


_PREDS: dict = {}


def _preds(system: str, split: str = "real_dev") -> dict:
    key = (system, split)
    if key not in _PREDS:
        p = PRED / system / f"{split}.jsonl"
        _PREDS[key] = {json.loads(l)["statement_id"]: json.loads(l) for l in open(p)} if p.exists() else {}
    return _PREDS[key]


def _threshold(system: str):
    p = PRED / system / "config.json"
    return json.loads(p.read_text()).get("threshold_real") if p.exists() else None


_SILVER: list = []


def _silver_by_note() -> dict:
    if not _SILVER:
        by = collections.defaultdict(list)
        p = ROOT / "data" / "processed" / "real_statements_silver.jsonl"
        if p.exists():
            for l in open(p):
                g = json.loads(l)
                by[g["note_id"]].append(g)
        for v in by.values():
            v.sort(key=lambda x: int(x["statement_id"].split("#")[1]))
        _SILVER.append(dict(by))
    return _SILVER[0]


_OUT_ORDER = (("bioclinicalbert@realdev", "BERT P"), ("llm_llama70b_zero", "Llama"), ("qwen2.5-1.5b_lora@realdev", "LoRA P"),
              ("qwen2.5-1.5b_yesno_zero@realdev", "Qwen-0 P"))


def _model_output(sid: str, systems=None, k: int = 2) -> str:
    """Actual outputs for one real-dev statement: a score vs its real-dev threshold, or the 70B LLM's JSON list. With `systems`,
    the first k of those (BERT, Llama, LoRA, Qwen-0 order) — the systems named on the card; otherwise BERT and Llama."""
    keys = [m for m, _ in _OUT_ORDER if m in systems][:k] if systems else [m for m, _ in _OUT_ORDER[:2]]
    out = []
    for m in keys:
        lab = dict(_OUT_ORDER)[m]
        if m == "llm_llama70b_zero":
            llm = _preds(m)
            note = _silver_by_note().get(sid.split("#")[0], [])
            if sid in llm and note:
                ids = [x["statement_id"] for x in note]
                flagged = [i for i, x in enumerate(ids, 1) if llm.get(x, {}).get("pred")]
                idx = ids.index(sid) + 1 if sid in ids else None
                out.append(f"Llama JSON {_flagged_txt(flagged, idx)} → [{idx}] {'listed' if llm[sid].get('pred') else 'not listed'}")
            continue
        b, thr = _preds(m).get(sid), _threshold(m)
        if b and b.get("score") is not None and thr is not None:
            out.append(f"{lab} = {_sc(b['score'])} {'≥' if b['score'] >= thr else '<'} {_sc(thr)}")
    return " · ".join(out)


def _io_example(c) -> dict | None:
    """One real-DEV critical statement through Bio_ClinicalBERT and the prompted 70B LLM (actual model outputs)."""
    bert, llm = _preds("bioclinicalbert@realdev"), _preds("llm_llama70b_zero")
    if not bert or not llm:
        return None
    gold = {g["statement_id"]: g for v in _silver_by_note().values() for g in v}
    cands = [g for sid, g in gold.items() if g["split"] == "real_dev" and g["binary"] and sid in bert and sid in llm
             and bert[sid]["pred"] and 40 <= len(g["text"]) <= 120]
    if not cands:
        return None
    g = sorted(cands, key=lambda x: (-int(llm[x["statement_id"]]["pred"]), len(x["text"])))[0]
    note = _silver_by_note()[g["note_id"]]
    idx = [x["statement_id"] for x in note].index(g["statement_id"]) + 1
    flagged = [i for i, x in enumerate(note, 1) if llm.get(x["statement_id"], {}).get("pred")]
    return {"text": g["text"], "section": g["section"] or "none", "prev": g["prev_text"], "next": g["next_text"],
            "score": bert[g["statement_id"]]["score"], "thr": _threshold("bioclinicalbert@realdev"), "llm_flagged": flagged, "idx": idx,
            "n_statements": len(note), "llm_pred": llm[g["statement_id"]]["pred"], "note_id": g["note_id"]}


def s_baselines(d, c):
    s = d.content_slide("Baselines and the first trained models", "All systems see the same statements and are scored on the same "
                        "splits; the shaded pair is the same model, zero-shot vs trained.", SEC4)
    rows = [["System", "Type", "Configuration", "Trained on"],
            ["R1: plan-section rule", "rule", "statements under a Recommendations / Plan header (the proposal's rule)", "no training"],
            ["R2: section + cue rule", "rule", "R1 + ConText-style cues (post-discharge vs history, negation, done); threshold",
             "no training"],
            ["Prompted LLMs: Llama-3.3-70B (4-bit), Qwen2.5-1.5B; gpt-oss-120B (MXFP4)", "prompted",
             "zero- and 2-shot (shots: 2 synthetic dev notes; gpt-oss: zero-shot, real notes only); numbered statements → JSON list; "
             "greedy, no threshold, no real-dev tuning", "no training"],
            ["Qwen2.5-1.5B yes/no score", "zero-shot", "section + statement + neighbours + question → P(yes)", "no training"],
            ["Qwen2.5-1.5B + LoRA", "fine-tuned", "same input; low-rank adapters (rank 8, top 16 layers), lr 1e-4, 1 epoch on all "
                                                  "positives + look-alikes + 25% of other statements", "synthetic train"],
            ["TF-IDF + logistic regression", "trained", "word 1–2 + char 3–5 grams + section token; class-balanced", "synthetic train"],
            ["Bio_ClinicalBERT (110M)", "fine-tuned", "section | statement [SEP] neighbours; 3 epochs (best by dev PR-AUC), lr 2e-5, "
                                                    "class-weighted", "synthetic train"]]
    d.table(s, 0.65, 1.72, 12.0, rows, col_w=[3.3, 1.05, 5.95, 1.7], font=11.5, row_h=0.45, header_h=0.36, bold_first_col=True,
            highlight_rows=(4, 5), align=["l", "c", "l", "c"])
    d.text(s, 0.65, 5.27, 12.0, 0.4, [[{"t": "Operating point: ", "bold": True, "color": D.NAVY},
                                       {"t": "max-F2 threshold (β = 2) chosen on dev — synthetic dev or the 20 real dev notes — never on test. "
                                             "Only scored systems get a real-dev threshold; prompted LLMs get no real-dev adaptation "
                                             "(a real-dev-shot variant is registered for the final)."}]], size=11.5,
           color=D.DARK)
    ex = _io_example(c)
    d.rect(s, 0.65, 5.72, 12.0, 1.23, fill=D.PANEL_TEAL, border=D.BORDER_TEAL)
    d.text(s, 0.82, 5.76, 11.7, 0.28, "ONE REAL-DEV STATEMENT, ACTUAL INPUT → OUTPUT", size=11, bold=True, color=D.TEAL)
    if ex is None:
        d.text(s, 0.82, 6.04, 11.7, 0.88, [[{"t": "Bio_ClinicalBERT: ", "bold": True, "color": D.NAVY},
                                           {"t": "[CLS] section | statement [SEP] previous […] next [SEP] → P(critical) vs dev threshold → label."}],
                                          [{"t": "Prompted LLM: ", "bold": True, "color": D.NAVY},
                                           {"t": "definition + numbered statements [1] … [n] → JSON list of critical statement numbers. "
                                                 "(Example filled from the predictions once the runs finish.)"}]], size=11.5)
    else:
        txt = ex["text"]
        ok = ex["thr"] is None or ex["score"] >= ex["thr"]
        d.text(s, 0.82, 6.02, 11.7, 0.92, [[{"t": f"“{_cut(txt, 120)}”", "bold": True, "color": D.DARK}],
                                          [{"t": "Bio_ClinicalBERT input: ", "bold": True, "color": D.NAVY},
                                           {"t": f"{ex['section'].lower()} | {_cut(txt, 44)} [SEP] {_cut(ex['prev'], 20)} […] {_cut(ex['next'], 20)}  →  "
                                                 f"P(critical) = {_sc(ex['score'])} {'≥' if ok else '<'} real-dev threshold {_sc(ex['thr'])} → "
                                                 f"{'CRITICAL ✓' if ok else 'missed ✗'}"}],
                                          [{"t": "Llama-3.3-70B (zero-shot): ", "bold": True, "color": D.NAVY},
                                           {"t": f"note as {ex['n_statements']} numbered statements → JSON "
                                                 f"{_flagged_txt(ex['llm_flagged'], ex['idx'])} → statement "
                                                 f"[{ex['idx']}] {'included ✓' if ex['llm_pred'] else 'missed ✗'}"}]], size=11)
    d.notes(s, "Configs: results/predictions/<system>/config.json and results/experiment_logs/. Prompt texts are stored in the LLM configs. "
               "LoRA = low-rank adapters: small trainable matrices added to a frozen model.")


def _rq_items(c) -> list:
    """One verdict per research-question pair: absolute F2 of both systems, ΔF2 with its interval, and the verdict
    ('better' only when the interval excludes 0; else 'no significant difference detected' — v2: absence of a significant
    difference is not evidence of equivalence, and no equivalence test was run)."""
    from consulttrace.report import results_figures as RF
    cp = ROOT / "results" / "metrics" / "comparisons_real_test.json"
    cmp_ = json.loads(cp.read_text()) if cp.exists() else {}
    items = []
    for k in RF.RQ_KEYS + RF.RQ_BOX_EXTRA:
        r = cmp_.get(k)
        if not r or not r.get("delta_f2"):
            continue
        prim = bool(r.get("primary"))
        lo, hi = r["delta_f2"]["ci_bonferroni2" if prim else "ci95"]
        a, b = RF.SHORT_AB[k]
        v = RF.verdict(lo, hi)
        tail = {"a": f"{a} better", "b": f"{b} better", "none": f"no significant difference detected (n = {r['n_notes']} notes)"}[v]
        if k == ABLATION_KEY and _ablation_text(short=True):
            tail = f"{tail} at the real-dev threshold; across thresholds {_ablation_text(short=True)}"
        items.append(((("★ " if prim else "") + RF.LABEL[k] + ": "),
                      f"F2 {r['a']['f2']:.2f} vs {r['b']['f2']:.2f}; ΔF2 {r['delta_f2']['value']:+.2f} [{lo:+.2f}, {hi:+.2f}] → {tail}"
                      + (" (97.5% CI)" if prim else " (95% CI, exploratory)")))
    return items


def _sens() -> dict:
    p = ROOT / "results" / "metrics" / "sensitivity_real_test.json"
    return json.loads(p.read_text()) if p.exists() else {}


def _dv(r: dict | None, key: str = "delta_f2") -> str:
    return "—" if not r or not r.get(key) else f"{r[key]['value']:+.2f}"


def _sens_items(c) -> list:
    """Two summary lines of the pre-registered sensitivity analyses (D25); the full table is a backup slide."""
    S_ = _sens()
    if not S_.get("primary"):
        return []
    P1, P2 = ("qwen2.5-1.5b_lora@realdev:qwen2.5-1.5b_yesno_zero@realdev", "bioclinicalbert@realdev:llm_llama70b_zero")
    p1, p2 = S_["primary"].get(P1) or {}, S_["primary"].get(P2) or {}
    tv = S_.get("threshold_variant", {})
    tf = (S_.get("threshold_free", {}) or {}).get("qwen2.5-1.5b_lora:qwen2.5-1.5b_yesno_zero") or {}
    pvr = (S_.get("prompt_variant") or {}).get("bioclinicalbert@realdev:llm_llama70b_rules_zero")
    items = [("Label convention (LoRA pair / BERT pair): ",
              f"without the {S_['subset_sizes']['a1_decided']['n_statements']} A1-decided labels ΔF2 "
              f"{_dv(p1.get('without_a1_decided'))} / {_dv(p2.get('without_a1_decided'))}"
              + (f"; Llama told our rules: BERT − Llama ΔF2 {_dv(pvr)} (F2 {pvr['a_f2']:.2f} vs {pvr['b_f2']:.2f})" if pvr else ""))]
    line = (f"synthetic-dev thresholds ΔF2 {_dv(tv.get('qwen2.5-1.5b_lora:qwen2.5-1.5b_yesno_zero'))} / "
            f"{_dv(tv.get('bioclinicalbert:llm_llama70b_zero'))}")
    tb = ((S_.get("exploratory_threshold_bootstrap") or {}).get("pairs") or {}).get(P1)
    if tb:
        line += (f"; real-dev threshold re-drawn {S_['exploratory_threshold_bootstrap']['n_boot']:,}×: LoRA gain > 0 in "
                 f"{100 * tb['share_positive']:.0f}% (exploratory)")
    if tf:
        line += f"; ranking without a threshold (PR-AUC) LoRA {tf['a_pr_auc']:.2f} vs zero-shot {tf['b_pr_auc']:.2f}"
    items.append(("Threshold checks (LoRA pair / BERT pair): ", line))
    return items


ABLATION_KEY = "bioclinicalbert@realdev:bioclinicalbert_no_distractors@realdev"


def _ci_txt(d: dict, ci: str = "ci95") -> str:
    lo, hi = d[ci]
    return f"{d['value']:+.2f} [{lo:+.2f}, {hi:+.2f}]"


def _ablation_text(short: bool = False) -> str:
    """The look-alike ablation (BERT with vs without look-alikes) under three lenses (exploratory)."""
    al = (((_sens().get("exploratory_ablation_lenses") or {}).get("pairs") or {}).get("bioclinicalbert:bioclinicalbert_no_distractors"))
    if not al or not al.get("real_dev_threshold") or not al.get("synthetic_dev_threshold") or not al.get("pr_auc"):
        return ""
    rd, sd, pr = al["real_dev_threshold"], al["synthetic_dev_threshold"], al["pr_auc"]
    signs = {_excl0(rd), _excl0(sd), _excl0(pr, "delta_pr_auc")}
    if _excl0(rd) == -1 and 1 in signs:
        verdict = ("hypothesis not supported at the real-dev operating point; the sign reverses with synthetic-dev thresholds "
                   "(threshold-dependent; not size- or class-matched)")
    elif _excl0(rd) == -1:
        verdict = "hypothesis not supported at the real-dev operating point (not size- or class-matched)"
    else:
        verdict = ("threshold-dependent" if {1, -1} <= signs else
                   "favours look-alikes" if 1 in signs else "favours no look-alikes" if -1 in signs else "no significant difference detected")
    if short:
        return (f"(synthetic-dev thresholds {_dv(sd)}, PR-AUC {pr['delta_pr_auc']['value']:+.2f}) → threshold-dependent")
    return (f"real-dev threshold {_ci_txt(rd['delta_f2'])} · synthetic-dev thresholds {_ci_txt(sd['delta_f2'])} · PR-AUC (ranking, "
            f"no threshold) {_ci_txt(pr['delta_pr_auc'])} → {verdict}")


def _fbeta(p, r, b: float):
    return None if p is None or r is None or (b * b * p + r) == 0 else (1 + b * b) * p * r / (b * b * p + r)


def _beta_text(c) -> str:
    """F-beta and note-level capture at the reported operating points (exploratory), point values only: LoRA, the prompted
    LLMs and the plan-section rule R1 (recall-heavy views reward any high-recall system, including the rule)."""
    ks = (("qwen2.5-1.5b_lora@realdev", "LoRA"), ("llm_gptoss120b_zero", "gpt-oss"), ("llm_llama70b_zero", "Llama"),
          ("rules_section", "R1 rule"))
    f3 = [(n, _fbeta(c.m(k, "real_test", "precision"), c.m(k, "real_test", "recall"), 3)) for k, n in ks]
    cap = [(n, c.m(k, "real_test", "note_complete_capture")) for k, n in ks]
    if any(v is None for _, v in f3 + cap):
        return ""
    return ("F3 " + " · ".join(f"{n} {v:.2f}" for n, v in f3) + "; notes fully captured "
            + " · ".join(f"{n} {_pct(v)}" for n, v in cap) + " (point values, no interval)")


PRIMARY_PAIRS = ("qwen2.5-1.5b_lora@realdev:qwen2.5-1.5b_yesno_zero@realdev", "bioclinicalbert@realdev:llm_llama70b_zero")
PROMPTED_PAIRS = ("qwen2.5-1.5b_lora@realdev:llm_llama70b_zero", "qwen2.5-1.5b_lora@realdev:llm_gptoss120b_zero")


def _mde(keys, conf: float) -> list:
    """Smallest |ΔF2| detectable with 80% power at n = 60 notes, per pair, at that pair's decision level:
    (z_{1-α/2} + z_0.80) × SE, with SE from the pair's 95% interval (normal approximation)."""
    from statistics import NormalDist
    z = NormalDist().inv_cdf
    out = []
    for k in keys:
        ci = (_cmp(k).get("delta_f2") or {}).get("ci95")
        if ci:
            out.append((z(1 - (1 - conf) / 2) + z(0.8)) * (ci[1] - ci[0]) / 2 / z(0.975))
    return out


def _mde_text(keys=PRIMARY_PAIRS, conf: float = 0.975) -> str:
    v = _mde(keys, conf)
    if not v:
        return ""
    lo, hi = f"{min(v):.2f}", f"{max(v):.2f}"
    return f"≈ {lo}" if lo == hi else f"≈ {lo}–{hi}"


def _rq_phrases(c) -> dict:
    """The two pre-registered verdicts in words, with the condition the LoRA result needs."""
    from consulttrace.report import results_figures as RF
    out = {}
    words = {"qwen2.5-1.5b_lora@realdev:qwen2.5-1.5b_yesno_zero@realdev":
             ("p1", {"a": "trained Qwen higher F2 (real-dev cut-off)", "b": "trained Qwen lower F2 (real-dev cut-off)",
                     "none": "no significant F2 difference for the trained Qwen"}),
             "bioclinicalbert@realdev:llm_llama70b_zero":
             ("p2", {"a": "BERT ahead of Llama-70B", "b": "Llama-70B ahead of BERT", "none": "no significant BERT–Llama-70B difference"})}
    for k, (slot, w) in words.items():
        r = _cmp(k)
        if not r.get("delta_f2"):
            return {}
        lo, hi = r["delta_f2"]["ci_bonferroni2" if r.get("primary") else "ci95"]
        out[slot] = w[RF.verdict(lo, hi)]
        out[slot + "_v"] = RF.verdict(lo, hi)
    tv = (_sens().get("threshold_variant") or {}).get("qwen2.5-1.5b_lora:qwen2.5-1.5b_yesno_zero")
    out["p1_needs_realdev"] = bool(out.get("p1_v") == "a" and tv and _excl0(tv) <= 0)
    return out


def _rq_title(c) -> str:
    """The two pre-registered verdicts in words (decided on F2 with the Bonferroni interval)."""
    ph = _rq_phrases(c)
    if ph:
        p2 = ph["p2"].replace("Llama-70B", "Llama")
        hl = _seed_hold(c, "lora")
        seed_fragile = bool(hl and ph.get("p1_v") != "none" and hl["k"] < hl["n"])
        if ph["p1_needs_realdev"] and seed_fragile:
            p1 = "LoRA F2 gain threshold- and seed-dependent"
        elif ph["p1_needs_realdev"]:
            p1 = "LoRA F2 gain needs a real-dev threshold"
        elif seed_fragile:
            p1 = "LoRA F2 gain seed-dependent"
        else:
            p1 = ph["p1"]
        return f"RQ: {p2}; {p1}"
    return "Research question: first answers with paired tests"


def _ens(pair: str) -> dict:
    """The final's registered seed-ensemble systems on silver labels (sensitivity → exploratory_seed_ensemble)."""
    return ((((_sens().get("exploratory_seed_ensemble") or {}).get("pairs")) or {}).get(pair)) or {}


ENS_LORA = "qwen2.5-1.5b_lora_seed_ensemble:qwen2.5-1.5b_yesno_zero@realdev"
ENS_BERT = "bioclinicalbert_seed_ensemble:llm_llama70b_zero"


def _lora_seeds_phrase(c) -> str:
    """LoRA's gain led by the three-seed result: 'ΔF2 +0.13 / +0.07 / +0.04 across seeds; seed ensemble +0.08 [+0.01, +0.15]'."""
    sd = _seed_deltas(c, LORA_SEED_KEYS, "qwen2.5-1.5b_yesno_zero@realdev")
    if len(sd) < 2:
        return ""
    e = _ens(ENS_LORA)
    return ("ΔF2 " + " / ".join(f"{v:+.2f}" for _, v, _ in sd) + " across seeds"
            + (f"; seed ensemble {_ci_txt(e['delta_f2'])}" if e.get("delta_f2") else ""))


def _ensemble_items(c) -> list:
    """Slide-14 line: the final's registered systems (seed ensembles) on silver labels, at 95% and the final's 98.33%."""
    el, eb = _ens(ENS_LORA), _ens(ENS_BERT)
    if not (el.get("delta_f2") and eb.get("delta_f2")):
        return []
    lv = 100 * (el.get("final_level") or 0.9833)
    zero = c.m("qwen2.5-1.5b_yesno_zero@realdev", "real_test", "pr_auc")
    pr = [c.m(k, "real_test", "pr_auc") for k in LORA_SEED_KEYS]
    rank = (f"; LoRA's ranking gain is positive in every seed (ΔPR-AUC {' / '.join(f'{x - zero:+.2f}' for x in pr)}, point values)"
            if zero is not None and None not in pr else "")
    fmt = lambda d: f"{_ci_txt(d)} ({lv:.2f}%: [{d['ci_final'][0]:+.2f}, {d['ci_final'][1]:+.2f}])"  # noqa: E731
    return [("Seed ensembles — the final's registered systems (exploratory, silver): ",
             f"LoRA − zero-shot {fmt(el['delta_f2'])} · BERT − Llama {fmt(eb['delta_f2'])}" + rank)]


def _rq_subtitle(c) -> str:
    """Slide-14 subtitle: the test, the decision rule and the seed robustness of the two verdicts."""
    base = "A − B on the 60 real test notes, paired bootstrap; ★ = registered primary (F2, Bonferroni)"
    hs = [(n, h) for n, h in (("BERT gap", _seed_hold(c, "bert")), ("LoRA gain", _seed_hold(c, "lora"))) if h]
    return base + (" · clear in " + ", ".join(f"{h['k']}/{h['n']} seeds ({n})" for n, h in hs) if hs else "")


def _rq_box_items(c) -> list:
    """The research-question slide's evidence box: the two primaries with what
    drives them, the look-alike ablation under three lenses, the not-distinguishable pairs with their detectable effect, and the
    seeds. Robustness, threshold checks and other metrics: _rq_more_items (backup)."""
    P1, P2 = "qwen2.5-1.5b_lora@realdev:qwen2.5-1.5b_yesno_zero@realdev", "bioclinicalbert@realdev:llm_llama70b_zero"
    r1, r2, S_ = _cmp(P1), _cmp(P2), _sens()
    items = []
    if r1.get("delta_f2"):
        v = {"a": "LoRA higher F2 at the real-dev threshold", "b": "zero-shot higher F2", "none": "no significant difference detected"}[
            _rq_phrases(c).get("p1_v", "none")]
        tv = (S_.get("threshold_variant") or {}).get("qwen2.5-1.5b_lora:qwen2.5-1.5b_yesno_zero")
        items.append(("★ LoRA vs the same Qwen zero-shot: ", f"F2 {r1['a']['f2']:.2f} vs {r1['b']['f2']:.2f}; ΔF2 "
                      f"{_ci_txt(r1['delta_f2'], 'ci_bonferroni2')} → {v} — via fewer false alarms (ΔP "
                      f"{_ci_txt(r1['delta_precision'], 'ci_bonferroni2')}); ΔR {_ci_txt(r1['delta_recall'], 'ci_bonferroni2')}"
                      + (f"; with synthetic-dev thresholds {_dv(tv)}" if tv else "")))
    if r2.get("delta_f2"):
        v = {"a": "BERT better", "b": "Llama-70B better", "none": "no significant difference detected"}[_rq_phrases(c).get("p2_v", "none")]
        items.append(("★ BERT vs Llama-70B zero-shot: ", f"F2 {r2['a']['f2']:.2f} vs {r2['b']['f2']:.2f}; ΔF2 "
                      f"{_ci_txt(r2['delta_f2'], 'ci_bonferroni2')} → {v} (★: 97.5% intervals)"))
    ab = _ablation_text()
    if ab:
        items.append(("Look-alikes (BERT with vs without, exploratory): ", ab))
    nd = [(n, r) for k, n in (("qwen2.5-1.5b_lora@realdev:llm_llama70b_zero", "Llama-70B"),
                               ("qwen2.5-1.5b_lora@realdev:llm_gptoss120b_zero", "gpt-oss")) if (r := _cmp(k)).get("delta_f2")]
    if nd:
        items.append(("LoRA vs the prompted LLMs: ", " · ".join(f"vs {n} {_ci_txt(r['delta_f2'])}" for n, r in nd)
                      + " → no significant difference detected (not evidence of equivalence)" * all(_excl0(r) == 0 for _, r in nd)
                      + (f"; detectable (80% power): |ΔF2| {_mde_text(PROMPTED_PAIRS, 0.95)} or more"
                         if _mde_text(PROMPTED_PAIRS, 0.95) else "")))
    return items + _rq_seed_items(c) + _ensemble_items(c)


def _rq_seed_items(c) -> list:
    sd_b, sd_l = _seed_deltas(c), _seed_deltas(c, LORA_SEED_KEYS, "qwen2.5-1.5b_yesno_zero@realdev")
    seeds = []
    for name, sd, which in (("BERT − Llama ", sd_b, "bert"), ("LoRA − zero-shot ", sd_l, "lora")):
        h = _seed_hold(c, which)
        if h:
            seeds.append(name + " / ".join(f"{v:+.2f}" for _, v, _ in sd) + f" (95% CI excludes 0 in {h['k']} of {h['n']})")
    if not seeds:
        return []
    return [("Seeds 13/14/15 (ΔF2): ", "; ".join(seeds) + ("" if len(sd_l) >= 2 else " — LoRA (primary #1) has one seed so far"))]


def _rq_more_items(c) -> list:
    """Robustness, threshold checks and other metrics of the two primaries (backup; moved off slide 14 after an internal review)."""
    P1, P2 = PRIMARY_PAIRS
    S_ = _sens()
    items = []
    prim = S_.get("primary") or {}
    a1 = [(prim.get(k) or {}).get("without_a1_decided") for k in (P1, P2)]
    cons = [((S_.get("exploratory_construct") or {}).get("pairs") or {}).get(k) for k in (P1, P2)]
    pvr = (S_.get("prompt_variant") or {}).get("bioclinicalbert@realdev:llm_llama70b_rules_zero")
    rob = []
    if all(a1):
        rob.append(f"without A1-decided labels {_dv(a1[0])} / {_dv(a1[1])}")
    if all(cons):
        rob.append(f"without non-recommendation positives {_dv(cons[0])} / {_dv(cons[1])}")
    if pvr:
        rob.append(f"Llama told our rules: BERT − Llama {_dv(pvr)}")
    if rob:
        items.append(("Robustness (LoRA pair / BERT pair): ", "; ".join(rob)))
    tv = (S_.get("threshold_variant") or {}).get("qwen2.5-1.5b_lora:qwen2.5-1.5b_yesno_zero")
    tb = ((S_.get("exploratory_threshold_bootstrap") or {}).get("pairs") or {}).get(P1)
    tf = (S_.get("threshold_free") or {}).get("qwen2.5-1.5b_lora:qwen2.5-1.5b_yesno_zero")
    th = []
    if tv:
        th.append(f"synthetic-dev thresholds {_dv(tv)}")
    if tb:
        th.append(f"real-dev threshold re-drawn {S_['exploratory_threshold_bootstrap']['n_boot']:,}×: > 0 in {100 * tb['share_positive']:.0f}%")
    if tf:
        th.append(f"ranking PR-AUC {tf['a_pr_auc']:.2f} vs {tf['b_pr_auc']:.2f}")
    if th:
        items.append(("Threshold (LoRA pair): ", "; ".join(th)))
    bt = _beta_text(c)
    if bt:
        items.append(("Other metrics (exploratory): ", bt))
    cal = _bert_calib_text()
    pa = [(n, c.m(k, "real_test", "pr_auc")) for k, n in (("qwen2.5-1.5b_lora@realdev", "LoRA"), ("bioclinicalbert@realdev", "BERT"),
                                                          ("qwen2.5-1.5b_yesno_zero@realdev", "Qwen zero-shot"))]
    pa = [(n, v) for n, v in pa if v is not None]
    if cal or pa:
        items.append(("BERT off-domain and ranking (moved from slide 13): ", (cal + ". " if cal else "")
                      + (f"PR-AUC = area under the precision–recall curve (chance ≈ {_chance_prauc(c):.2f}): "
                         + " · ".join(f"{n} {v:.2f}" for n, v in pa) + "." if pa else "") + _seed_text(c)))
    for lab, txt in _summary_points(c, full=True):
        if lab.startswith(("Pre-registered", "Look-alikes")):
            items.append((lab.replace(": ", " (moved from the summary slide): "), txt))
    return items


def s_rq_robustness(d, c):
    s = d.content_slide("Backup — the two primaries: robustness and other metrics",
                        "Exploratory unless marked; A − B on the 60 real test notes; full sensitivity table on the previous slide",
                        "Backup")
    items = _rq_more_items(c)
    if not items:
        d.text(s, 0.7, 2.0, 11, 0.5, "[pending: sensitivity analyses]", size=14, color=D.GREY)
        return
    _findings_box(d, s, 1.8, 5.1, items, title="Moved from the results, research-question and summary slides", size=12)
    d.notes(s, "Recall-heavy metrics (F3, notes fully captured) reward any high-recall system, including the plan-section rule. "
               "Source: results/metrics/sensitivity_real_test.json, comparisons_real_test.json and the metrics files.")


def s_rq(d, c):
    s = d.content_slide(_rq_title(c), _rq_subtitle(c), SEC5)
    _fig(d, s, RFIG / "fig_comparisons_rq_v2.png", 0.65, 1.66, w=12.0)
    items = _rq_box_items(c)
    if items:
        _findings_box(d, s, 3.98, 2.97, items, title="Does training on synthetic notes with look-alikes beat prompting? "
                      "(vs silver labels from one LLM; preliminary)", size=12)
    d.notes(s, "Source: results/metrics/comparisons_real_test.json (python -m consulttrace.eval.compare) and "
               "sensitivity_real_test.json (python -m consulttrace.eval.sensitivity). Primary comparisons were pre-registered in "
               "configs/primary_comparisons.yaml before any result of the compared systems (decision D21; an earlier sanity run of "
               "another prompt was deleted, run log), the sensitivity analyses before any evaluation of them (D25); 'better' only when "
               "the interval excludes 0. Robustness, threshold checks, F3 and note capture: backup. Minimum detectable effect: "
               "(z + 0.84) × SE from each pair's 95% interval (normal approximation).")


def sensitivity_rows() -> list | None:
    """Rows of the sensitivity table (backup slide): A vs B → A − B [95% CI] per analysis and primary pair."""
    S_ = _sens()
    if not S_.get("primary"):
        return None
    P1, P2 = ("qwen2.5-1.5b_lora@realdev:qwen2.5-1.5b_yesno_zero@realdev", "bioclinicalbert@realdev:llm_llama70b_zero")

    def cell(r, key="delta_f2", m="f2"):
        if not r or not r.get(key):
            return "—"
        lo, hi = r[key]["ci95"]
        return f"{r[f'a_{m}']:.2f} vs {r[f'b_{m}']:.2f} → {r[key]['value']:+.2f} [{lo:+.2f}, {hi:+.2f}]"
    sz = S_.get("subset_sizes", {})
    rows = [["Analysis", "Notes · statements · critical", "LoRA − same Qwen zero-shot", "BERT − Llama-70B zero-shot"]]
    spec = [("all", "All real test statements (ΔF2)", "delta_f2", "f2"),
            ("without_a1_decided", "Without the labels decided by rule A1 (ΔF2)", "delta_f2", "f2"),
            ("both_annotators_critical", "Positives both blind annotators called CRITICAL (recall)", "delta_recall", "recall"),
            ("adjudication_decided_positives", "Positives decided by adjudication (recall)", "delta_recall", "recall"),
            ("screened_yes_notes", "Notes screened 'yes' only (ΔF2)", "delta_f2", "f2"),
            ("without_uncertain", "Without uncertain silver labels (ΔF2)", "delta_f2", "f2")]
    for key, name, dk, m in spec:
        z = sz.get(key, {})
        rows.append([name, f"{z.get('n_notes', '—')} · {z.get('n_statements', 0):,} · {z.get('n_critical', '—')}",
                     cell((S_["primary"].get(P1) or {}).get(key), dk, m), cell((S_["primary"].get(P2) or {}).get(key), dk, m)])
    tv = S_.get("threshold_variant", {})
    rows.append(["Synthetic-dev thresholds, no real data (ΔF2)", "60 · all · all", cell(tv.get("qwen2.5-1.5b_lora:qwen2.5-1.5b_yesno_zero")),
                 cell(tv.get("bioclinicalbert:llm_llama70b_zero"))])
    tf = (S_.get("threshold_free", {}) or {}).get("qwen2.5-1.5b_lora:qwen2.5-1.5b_yesno_zero")
    rows.append(["Ranking without a threshold (PR-AUC)", "60 · all · all", cell(tf, "delta_pr_auc", "pr_auc") if tf else "—",
                 "n/a (no LLM scores)"])
    tb = (S_.get("exploratory_threshold_bootstrap") or {}).get("pairs") or {}

    def bcell(r):
        if not r:
            return "—"
        rg = r.get("threshold_range95") or r.get("ci95")
        return (f"ΔF2 median {r['median_delta_f2']:+.2f}, middle 95% of thresholds [{rg[0]:+.2f}, {rg[1]:+.2f}]; "
                f"> 0 in {100 * r['share_positive']:.0f}%")
    if tb:
        rows.append([f"Real-dev threshold re-drawn {S_['exploratory_threshold_bootstrap']['n_boot']:,}×, test notes fixed (exploratory)",
                     "20 dev → 60 test", bcell(tb.get(P1)), bcell(tb.get(P2))])
    pv_ = S_.get("prompt_variant") or {}
    if pv_.get("bioclinicalbert@realdev:llm_llama70b_rules_zero"):
        rows.append(["Llama-70B told our labelling rules (D26; ΔF2)", "60 · all · all", "—",
                     cell(pv_.get("bioclinicalbert@realdev:llm_llama70b_rules_zero"))])
    con = S_.get("exploratory_construct") or {}
    if con.get("pairs"):
        rows.append([f"Without the {con['n_removed']} non-recommendation positives (medication-list, HPI, ROS lines; exploratory)",
                     f"60 · {(sz.get('all', {}).get('n_statements') or 0) - con['n_removed']:,} · {con['n_critical_left']}"
                     if sz.get("all", {}).get("n_statements") else f"60 · — · {con['n_critical_left']}",
                     cell(con["pairs"].get(P1)), cell(con["pairs"].get(P2))])
    return rows


def s_sensitivity(d, c):
    s = d.content_slide("Backup — sensitivity analyses of the two primary comparisons",
                        "Registered unless marked exploratory · 95% paired bootstrap · secondary, not overriding the decision — but "
                        "see the synthetic-dev threshold row", "Backup")
    rows = sensitivity_rows()
    if not rows:
        d.text(s, 0.7, 2.0, 11, 0.5, "[pending: sensitivity analyses]", size=14, color=D.GREY)
        return
    S_ = _sens()
    P2 = "bioclinicalbert@realdev:llm_llama70b_zero"
    d.table(s, 0.65, 1.72, 12.0, rows, col_w=[3.6, 2.0, 3.2, 3.2], font=11, row_h=min(0.5, 4.75 / max(1, len(rows) - 1)),
            header_h=0.42, bold_first_col=True, align=["l", "c", "c", "c"])
    d.notes(s, "Quote if asked: without the A1-decided labels, BERT − Llama-70B ΔF2 = "
            + _dv((S_["primary"].get(P2) or {}).get("without_a1_decided")) + ". Cells: A vs B → A − B [95% CI]. Positives-only rows "
            "compare recall (precision is undefined without negatives). Source: results/metrics/sensitivity_real_test.json.")


def s_rq_all(d, c):
    s = d.content_slide("Backup — all paired comparisons on the real test notes", "A − B, note-level paired bootstrap; exploratory "
                        "pairs at 95%; ★ primary at 97.5% (Bonferroni).", "Backup")
    _fig(d, s, RFIG / "fig_comparisons_real_test_v2.png", 0.65, 1.75, w=12.0, h=4.75)
    lg = _cmp("qwen2.5-1.5b_lora@realdev:llm_gptoss120b_zero")
    bp = [r for k in PROMPTED if (r := _cmp(f"bioclinicalbert@realdev:{k}")).get("delta_f2")]
    if lg.get("delta_f2"):
        lo, hi = lg["delta_f2"]["ci95"]
        below = bp and all(_excl0(r, ci="ci_bonferroni2" if r.get("primary") else "ci95") < 0 for r in bp)
        d.text(s, 0.65, 6.55, 12.0, 0.4, f"Reading: LoRA vs gpt-oss-120B ΔF2 {lg['delta_f2']['value']:+.2f} [{lo:+.2f}, {hi:+.2f}] "
               + ("(no significant difference detected)" if lo <= 0 <= hi else "") + (f"; BERT is below each of the {len(bp)} prompted large LLMs."
                                                                       if below else "."), size=11.5, color=D.DARK)
    items = _rq_items(c)
    d.notes(s, "Quote if asked: " + ("; ".join(a + b for a, b in items[:2]) if items else "comparisons pending."))


def _ablation_context() -> tuple | None:
    """v2: (removed planted look-alikes that stay visible as the previous or next statement of a retained training statement,
    removed look-alikes) in BERT's no-look-alike training set (bert_classifier --train-filter no_distractors drops statements
    with planted and not binary). BERT's input carries the neighbouring sentences (prev_text / next_text, taken from the full
    note), so these removed sentences are still seen as context."""
    p = ROOT / "data" / "processed" / "synthetic_statements.jsonl"
    if not p.exists():
        return None
    removed_flag, removed = {}, []
    with open(p, encoding="utf-8") as f:
        for line in f:
            r = json.loads(line)
            if r.get("split") != "train":
                continue
            nid, idx = r["statement_id"].rsplit("#", 1)
            rem = bool(r.get("planted")) and not r.get("binary")
            removed_flag[(nid, int(idx))] = rem
            if rem:
                removed.append((nid, int(idx)))
    vis = sum(any(removed_flag.get((nid, j)) is False for j in (i - 1, i + 1)) for nid, i in removed)
    return vis, len(removed)


def _ablation_sizes() -> list:
    out = []
    for name in ("bioclinicalbert", "bioclinicalbert_no_distractors"):
        lg = ROOT / "results" / "experiment_logs" / f"{name}.json"
        if lg.exists():
            j = json.loads(lg.read_text())
            if j.get("n_train") and j.get("n_pos") is not None:
                out.append((j["n_train"], j["n_pos"]))
    return out


def s_ablation(d, c):
    """v2: a MAIN slide (was a backup in v1). The original hypothesis — look-alikes in training help on real notes — is shown
    with the result at the reported operating point, the threshold dependence and why the ablation is not controlled."""
    al = (((_sens().get("exploratory_ablation_lenses") or {}).get("pairs") or {}).get("bioclinicalbert:bioclinicalbert_no_distractors")) or {}
    rd, sd, pr = al.get("real_dev_threshold") or {}, al.get("synthetic_dev_threshold") or {}, al.get("pr_auc") or {}
    neg = bool(rd) and _excl0(rd) == -1
    s = d.content_slide("Look-alikes in training: hypothesis not supported at the real-dev cut-off" if neg else
                        "Look-alikes in training: what the ablation shows",
                        "Same BERT trained with vs without the planted look-alike statements · 60 real test notes, silver labels · one "
                        "seed, exploratory", SEC5)
    _fig(d, s, RFIG / "fig_ablation_fp_real.png", 0.65, 1.75, w=6.4)
    rows = [["System", "Real F2", "Recall", "Precision", "IH-plan FP"]]
    for k in ("bioclinicalbert@realdev", "bioclinicalbert_no_distractors@realdev", "tfidf_lr@realdev", "tfidf_lr_no_distractors@realdev"):
        if k not in c.metrics:
            continue
        fpt = (c.metrics[k]["splits"].get("real_test", {}).get("fp_by_type", {}) or {}).get("INPATIENT_PLAN", {})
        rows.append([SYS_SHORT.get(k, k), _f(c.m(k, "real_test", "f2")), _f(c.m(k, "real_test", "recall")),
                     _f(c.m(k, "real_test", "precision")), _pct(fpt.get("rate"))])
    if len(rows) > 1:
        d.table(s, 7.25, 1.78, 5.4, rows, col_w=[2.2, 0.75, 0.75, 0.85, 0.85], font=11, row_h=0.42, header_h=0.4,
                bold_first_col=True, align=["l", "c", "c", "c", "c"])
    sz, ctx = _ablation_sizes(), _ablation_context()
    caveat = []
    if len(sz) == 2:
        caveat.append(f"training sets {sz[0][0]:,} vs {sz[1][0]:,} statements, {100 * sz[0][1] / sz[0][0]:.1f}% vs "
                      f"{100 * sz[1][1] / sz[1][0]:.1f}% positive (same {sz[0][1]:,} positives)")
    if ctx:
        caveat.append(f"{ctx[0]:,} of {ctx[1]:,} removed look-alikes ({100 * ctx[0] / max(1, ctx[1]):.0f}%) stay visible as neighbour context")
    caveat.append("one seed; the LoRA ablation is not run yet")
    y_tab = 1.78 + 0.4 + 0.42 * (len(rows) - 1) + 0.12
    d.rect(s, 7.25, y_tab, 5.4, 5.3 - y_tab, fill=D.PANEL, border=D.BORDER)
    d.text(s, 7.4, y_tab + 0.05, 5.1, 0.3, "NOT A CONTROLLED ABLATION", size=11, bold=True, color=D.TEAL)
    d.text(s, 7.4, y_tab + 0.35, 5.15, 5.3 - y_tab - 0.4, "; ".join(caveat) + ".", size=11, color=D.SLATE)
    a = c.metrics.get("bioclinicalbert@realdev", {}).get("splits", {}).get("real_test", {}).get("fp_by_type", {}).get("INPATIENT_PLAN", {})
    b = c.metrics.get("bioclinicalbert_no_distractors@realdev", {}).get("splits", {}).get("real_test", {}).get("fp_by_type", {}).get(
        "INPATIENT_PLAN", {})
    items = []
    if rd.get("delta_f2"):
        items.append(("At the real-dev cut-off: ", f"F2 {rd['a_f2']:.2f} with vs {rd['b_f2']:.2f} without look-alikes, ΔF2 "
                      f"{_ci_txt(rd['delta_f2'])} (95% CI), although in-hospital-plan false alarms fall "
                      f"({_pct(b.get('rate'))} without → {_pct(a.get('rate'))} with)."))
    if sd.get("delta_f2") and pr.get("delta_pr_auc"):
        items.append(("Threshold-dependent: ", f"with synthetic-dev cut-offs ΔF2 {_ci_txt(sd['delta_f2'])}; ranking without a "
                      f"cut-off (PR-AUC) {_ci_txt(pr['delta_pr_auc'])}."))
    items.append(("So: ", ("the original hypothesis is not supported at this operating point, but we cannot conclude that look-alikes "
                           "themselves harm generalisation → a size- and class-matched ablation (BERT + LoRA, 3 seeds) is planned."
                           if neg else "no conclusion yet → a size- and class-matched ablation (BERT + LoRA, 3 seeds) is planned.")))
    _findings_box(d, s, 5.42, 1.53, items, title="What the ablation shows (exploratory)", size=12)
    d.notes(s, "Source: results/metrics/sensitivity_real_test.json (exploratory_ablation_lenses), comparisons_real_test.json, "
               "results/metrics/bioclinicalbert*@realdev.json, results/experiment_logs/bioclinicalbert*.json; the context count is "
               "recomputed from data/processed/synthetic_statements.jsonl (removed = planted look-alikes of the train split; visible = "
               "the previous or next statement is kept, and BERT's input carries both neighbours). Shown in the main deck from v2 on "
               "(v1: backup slide). Not pre-registered; one seed per configuration.")


def _rq_pairs() -> list:
    from consulttrace.report import results_figures as RF
    return [(k, RF.LABEL[k]) for k in RF.RQ_KEYS]


RQ_PAIRS = _rq_pairs()  # (pair key, label) — the same labels as the forest plot
ERR_MODELS = (("bioclinicalbert@realdev", "BERT"), ("qwen2.5-1.5b_lora@realdev", "LoRA"), ("qwen2.5-1.5b_yesno_zero@realdev", "Qwen-0"),
              ("llm_llama70b_zero", "Llama"))


def _err_totals() -> dict:
    """Total FN / FP per model on real dev (denominators for the category counts)."""
    p = ROOT / "results" / "error_analysis" / "errors_real_dev.jsonl"
    tot = collections.Counter()
    if p.exists():
        for l in open(p):
            r = json.loads(l)
            tot[(r["model"], r["error"])] += 1
    return tot


def _err_count(cat: dict, tot: dict, models=ERR_MODELS) -> str:
    cnt = cat.get("count", "")
    if isinstance(cnt, dict):
        out = []
        for k, _ in models:
            n = tot.get((k, cat.get("kind", "")))
            out.append(f"{cnt.get(k, 0)}/{n}" if n else str(cnt.get(k, 0)))
        return " · ".join(out)
    return str(cnt)


def _is_suspect(name) -> bool:
    """The label-quality category (the silver label, not the model, may be wrong)."""
    return str(name or "").lower().startswith("silver-label")


def _cat_total(t: dict) -> float:
    cnt = t.get("count")
    return sum(v for v in cnt.values() if isinstance(v, (int, float))) if isinstance(cnt, dict) else (cnt or 0)


def _sorted_categories(c, suspects: bool = False) -> list:
    """Model-error categories by total errors of the four systems; the silver-label suspects only when asked for."""
    tax = [t for t in c.err.get("categories", []) if suspects or not _is_suspect(t.get("name"))]
    return sorted(tax, key=lambda t: -_cat_total(t))


def _suspects(c) -> dict | None:
    return next((t for t in c.err.get("categories", []) if _is_suspect(t.get("name"))), None)


def s_errors(d, c):
    s = d.content_slide("Error analysis: what the systems get wrong on real notes",
                        "Real DEV notes only (test errors never read) · FN = missed critical · FP = look-alike flagged · "
                        "k/n = category errors / all FN or FP", SEC5)
    tax = _sorted_categories(c)
    sus = _suspects(c)
    tot = _err_totals()
    have = ([(k, n) for k, n in ERR_MODELS if any(k in (cat.get("count") or {}) for cat in tax + ([sus] if sus else []))]
            or list(ERR_MODELS[:1]))
    rows = [["Error category", "Kind", " · ".join(n for _, n in have) + " (k/n)", "Likely cause (hypothesis)",
             "Effect on the family doctor", "Fix we will test"]]
    for cat in tax[:5]:
        rows.append([cat.get("name", ""), cat.get("kind", ""), _err_count(cat, tot, have), _cut(cat.get("cause", ""), 90),
                     _cut(cat.get("impact", ""), 80), _cut(cat.get("fix", ""), 90)])
    if len(rows) == 1:
        rows.append(["[pending error analysis]", "", "", "", "", ""])
    d.table(s, 0.65, 1.75, 12.0, rows, col_w=[2.05, 0.55, 2.3, 2.6, 1.95, 2.55], font=11.5, row_h=0.74, header_h=0.5,
            bold_first_col=True, align=["l", "c", "c", "l", "l", "l"], highlight_rows=(1,) if len(rows) > 2 else ())
    if sus:  # label quality, kept apart from the model errors
        n = len(c.err.get("silver_label_suspects") or []) or sus.get("n_statements")
        d.rect(s, 0.65, 6.0, 12.0, 0.56, fill=D.PANEL_TEAL, border=D.BORDER_TEAL)
        d.text(s, 0.8, 6.04, 11.7, 0.5, [[{"t": "Label check: ", "bold": True, "color": D.TEAL},
                                          {"t": f"{D.NUM_WORDS.get(n, n) if isinstance(n, int) else n} statements may carry the wrong "
                                                "silver label (false alarms "},
                                          {"t": _err_count(sus, tot, have).replace(" · ", " / "), "bold": True},
                                          {"t": ")" + _contested_short(c) + " → re-judged in the human gold pass; not relabelled."}]],
               size=11.5, color=D.DARK)
    chk = c.err.get("checked_by")
    d.text(s, 0.65, 6.62, 12.0, 0.33, "Qwen-0 = Qwen2.5-1.5B yes/no scorer, zero-shot · categories: fixed rules + an LLM agent (Claude Opus 5.5) that read "
           "every error · " + (f"checked by {chk}." if chk else "human re-check pending."), size=11, color=D.SLATE)
    d.notes(s, "Source: results/error_analysis/error_taxonomy.json and error_analysis.md (every real-dev error of the four "
               "pre-registered systems; per-error categories in error_categories_real_dev.csv). Kinds: FN = missed critical statement, "
               "FP = look-alike flagged as critical. Fixes map to rows of the completion plan (data v2, model improvement, gold pass). "
               "Label check in full: the silver-label suspects are statements where the label, not the model, may be wrong; their "
               "false alarms per system are listed in the order " + " · ".join(nm for _, nm in have) + "." + _contested_text(c) +
               " Qwen-0 is the Qwen2.5-1.5B yes/no scorer before LoRA. The categories were assigned by fixed rules on the silver label "
               "plus an LLM agent of the labelling model (Claude Opus 5.5) that read every error.")


def _contested_short(c) -> str:
    """Slide-16 form of _contested_text."""
    cm = c.err.get("contested_misses") or {}
    n, of, st = cm.get("rows"), cm.get("rows_total"), cm.get("n_statements")
    return (f"; {n} of {of} misses" + (f" ({st} statements)" if st else "") + " were called not critical by both blind annotators"
            if None not in (n, of) else "")


def _contested_text(c) -> str:
    """Misses on statements that both blind annotators called not critical (the label itself is contested)."""
    cm = c.err.get("contested_misses") or {}
    n, of, st = cm.get("rows"), cm.get("rows_total"), cm.get("n_statements")
    return (f" {n} of the {of} misses" + (f" ({st} statements)" if st else "") + " are labels both blind annotators called not "
            "critical." if None not in (n, of) else "")


def _cue_split_text(c, system: str = "bioclinicalbert@realdev", name: str = "BERT") -> str:
    """Real-dev in-hospital plans flagged with vs without a timing cue (error taxonomy, dev only)."""
    cat = next((k for k in c.err.get("categories", []) if (k.get("cue_split") or {}).get("per_system")), None)
    v = ((cat or {}).get("cue_split") or {}).get("per_system", {}).get(system)
    if not v:
        return ""
    (a, b), (x, y) = v["with_cue"].split("/"), v["without_cue"].split("/")
    return f"{name} flags {a} of {b} with a timing word vs {x} of {y} without"


TRAINED_ERR = ("bioclinicalbert@realdev", "qwen2.5-1.5b_lora@realdev")


def _example_picks(c) -> tuple[list, list]:
    """Slide-17 cards by rule (the taxonomy lists each category's examples by how many systems get them wrong): the top
    undisputed example (not a contested miss or silver-label suspect) of the largest false-alarm category, of the largest miss category of the trained systems (BERT + LoRA), and of
    the largest miss category overall (if different; else of the second false-alarm category); then two hard successes."""
    ex = c.err.get("examples", []) or []
    disputed = set((c.err.get("contested_misses") or {}).get("statements") or []) | {
        x.get("statement_id") if isinstance(x, dict) else x for x in (c.err.get("silver_label_suspects") or [])}
    succ = [e for e in ex if e.get("kind") == "success" or str(e.get("category", "")).lower().startswith("success")]
    # revision 2 (D28): failure cards show undisputed labels only; disputed ones go to the human gold pass (slide 16)
    fail = [e for e in ex if e not in succ and not _is_suspect(e.get("category"))
            and not e.get("disputed") and e.get("statement_id") not in disputed]
    cats = _sorted_categories(c)
    fp = [k for k in cats if k.get("kind") == "FP"]
    fn = [k for k in cats if k.get("kind") == "FN"]
    fn_trained = sorted(fn, key=lambda k: -sum((k.get("count") or {}).get(m, 0) for m in TRAINED_ERR))
    want = [k.get("name") for k in fp[:1] + fn_trained[:1]]
    third = next((k for k in fn if k.get("name") not in want), None) or (fp[1] if len(fp) > 1 else None)
    if third:
        want.append(third.get("name"))
    pick = [e for e in (next((e for e in fail if e.get("category") == w), None) for w in want) if e]
    pick += [e for e in fail if e not in pick][: 3 - len(pick)]
    return pick[:3], succ[:2]


def s_examples(d, c):
    s = d.content_slide("Real examples: successes and failures", "Real DEV statements, actual outputs, likely cause · per category, "
                        "the undisputed statement most systems get wrong (rule revised twice, on dev)", SEC5)
    fail, succ = _example_picks(c)
    if not fail:
        d.text(s, 0.7, 2.0, 11, 0.5, "[pending error examples]", size=14, color=D.GREY)
        return
    pick = fail + succ
    y = 1.75
    for e in pick[:5]:
        names = [dict(ERR_MODELS).get(m, SYS_TINY.get(m, m)) for m in (e.get("systems") or e.get("predicted_by") or [])]
        is_succ = e in succ
        d.rect(s, 0.65, y, 12.0, 0.98, fill=D.PANEL_TEAL if is_succ else D.WHITE, border=D.BORDER_TEAL if is_succ else D.BORDER)
        d.chip(s, 0.78, y + 0.1, 1.9, e.get("gold", "OTHER"), h=0.32, size=11)
        d.text(s, 0.78, y + 0.52, 1.9, 0.3, "✓ success" if is_succ else ("✗ missed" if e.get("gold") == "CRITICAL" else "✗ false alarm"),
               size=11, bold=True, color=D.TEAL if is_succ else D.NAVY, align="c")
        d.text(s, 2.85, y + 0.04, 9.7, 0.5, f"“{_cut(e.get('text', ''), 165)}”", size=12, color=D.DARK)
        mo = _model_output(e["statement_id"], e.get("systems") or e.get("predicted_by")) if e.get("statement_id") else ""
        d.text(s, 2.85, y + 0.5, 9.7, 0.46, [[{"t": ("Right: " if is_succ else "Wrong: "), "bold": True, "color": D.NAVY},
                                              {"t": ", ".join(names) or "—"},
                                              {"t": "   Output: " if mo else "", "bold": True, "color": D.NAVY}, {"t": mo},
                                              {"t": "   Why: ", "bold": True, "color": D.NAVY},
                                              {"t": _cut(e.get("cause", ""), 110), "color": D.SLATE}]], size=11.5)
        y += 1.04
    d.notes(s, "Examples come from results/error_analysis/error_taxonomy.json (real MTSamples dev notes, public sample transcriptions); "
               "model outputs are read from results/predictions/*/real_dev.jsonl. Cards: the top example of the largest false-alarm "
               "category, of the trained systems' largest miss category and of the largest miss category overall, then two successes "
               "that most other systems get wrong. The selection rule was revised once after the first id-order picks returned "
               "fragments ('None.'); dev data only; it changes the illustration, never a number. Names as on the error slide: "
               "Qwen-0 = Qwen2.5-1.5B zero-shot, LoRA = the same model fine-tuned; P = the model's score vs its real-dev threshold.")


def yaml_load(path):
    import yaml
    return yaml.safe_load(path.read_text()) if path.exists() else None


def _plan_cfg() -> dict:
    """v2: the revised completion plan (configs/midterm_plan_v2.yaml); v1's configs/midterm_plan.yaml is left unchanged."""
    import yaml
    p = ROOT / "configs" / "midterm_plan_v2.yaml"
    return yaml.safe_load(p.read_text(encoding="utf-8")) if p.exists() else {}


def s_plan(d, c):
    cfg = _plan_cfg()
    ok = bool(cfg.get("confirmed"))
    fa = (yaml_load(ROOT / "configs" / "primary_comparisons.yaml") or {}).get("final_analysis")
    s = d.content_slide("Completion plan (weeks 9–15)", ("Test notes stay closed until every system is frozen; final analysis registered "
                        "in advance" if fa else "Prioritised by what the midterm evidence says is weakest") +
                        ("" if ok else " · owners and dates to confirm"), SEC6)
    rows = [["When", "Task (technical scope)", "Owner", "Expected output", "Risk", "Fallback"]]
    hc = _human_check()
    ss = _seed_stats(c)
    for r in cfg.get("rows", []):
        if r.get("id") == "human_check" and hc:
            r = dict(r, task=f"✓ Blind human check done: {hc['n_notes']} notes, κ = {hc['kappa_hs']:.2f} vs silver",
                     output="Reported on the label-quality slide", risk="—", fallback="—")
        if r.get("id") == "seeds" and ss and ss["n"] >= 3:
            sl = _seed_stats(c, keys=LORA_SEED_KEYS)
            if sl and sl["n"] >= 3 and r.get("drop_if_all_seeds_done"):
                continue  # done: both trained primaries have 3 seeds (results slides); later seeds are part of tuning
            r = dict(r, task=(r.get("task_if_all_seeds_done") if sl and sl["n"] >= 3 else None)
                     or r.get("task_if_bert_seeds_done", r["task"]))
        rows.append([r["when"], r["task"], r["owner"], r["output"], r["risk"], r["fallback"]])
    d.table(s, 0.65, 1.75, 12.0, rows, col_w=[1.45, 4.0, 1.2, 1.95, 1.6, 1.8], font=11,
            row_h=min(0.62, 4.75 / max(1, len(rows) - 1)), header_h=0.4, bold_first_col=True, align=["l", "l", "c", "l", "l", "l"],
            highlight_rows=(1,) if not hc else ())  # the first thing the script asks for: the blind human check
    d.notes(s, ("Test-set firewall (D30): the 60 test notes are opened only for blind human labelling of their gold set (other statements "
               "keep silver → hybrid gold–silver; full annotation preferred if time allows), after every system is frozen; data "
               "v2, tuning and their checks use real dev + unlabelled MTSamples only; the final analysis is registered and hashed now "
               "(configs/primary_comparisons.yaml, final_analysis) — a second, disclosed use of the same 60 notes. " if fa else "")
            + f"Dates assume semester week 1 = {cfg.get('week1', '?')} (midterm week 9); the lecturer's guide places the midterm talk in "
              "week 8 — check the Moodle schedule. Plan rows live in configs/midterm_plan_v2.yaml "
            + ("(owners and dates confirmed by the team). " if ok else "(v2 changes are proposals: set confirmed: true once the team "
                                                                         "agrees owners and dates; † = added in v2). ")
            + "Each row maps to an observed weakness: silver labels (blind "
               "check, dev gold, test gold), seeds, the look-alike question and the label convention (ablations), untuned models "
               "(tuning), the EDA realism/cue gaps, the QA findings and the error categories (data v2). Systems freeze on Jan 9 so "
               "the test gold labelling and the registered analysis fit before the week-13 talk. Owner = accountable person; the "
               "other member reviews.")


def _cmp(key: str) -> dict:
    cp = ROOT / "results" / "metrics" / "comparisons_real_test.json"
    return (json.loads(cp.read_text()) if cp.exists() else {}).get(key) or {}


def _excl0(r: dict | None, key: str = "delta_f2", ci: str = "ci95") -> int:
    """+1 / -1 when the interval excludes 0 (sign of the effect), else 0."""
    if not r or not r.get(key):
        return 0
    lo, hi = r[key][ci]
    return 1 if lo > 0 else (-1 if hi < 0 else 0)


def _summary_points(c, full: bool = False) -> list:
    """Slide-19 evidence bullets: the answer in one sentence, the pre-registered results with their caveats, the look-alike
    question, the synthetic -> real gap and the honest status."""
    P1, P2 = "qwen2.5-1.5b_lora@realdev:qwen2.5-1.5b_yesno_zero@realdev", "bioclinicalbert@realdev:llm_llama70b_zero"
    S_ = _sens()
    r1, r2, ph = _cmp(P1), _cmp(P2), _rq_phrases(c)
    pts = []
    top = _best(c, [k for k in SYS_SHORT if k in c.metrics])
    trained_best = _best(c, list(TRAINED))
    ab = _ablation_text(short=True)
    if ph and top[0]:
        beats = trained_best[0] and trained_best[1] is not None and top[0] in PROMPTED and trained_best[1] < top[1]
        pts.append(("Answer so far (vs silver labels from one LLM): ",
                    ("not yet — no trained model beats the best prompted LLM" if beats else "mixed")
                    + f" ({ph['p2'].replace('Llama-70B beats BERT', 'BERT is worse than Llama-70B')}"
                    + (f", {_seed_hold_text(c, 'bert')}" if _seed_hold_text(c, "bert") and ph.get("p2_v") != "none" else "")
                    + "; LoRA is not distinguishable from them at n = 60)"
                    + (f"; training gives a 1.5B model a small gain, only with a real-dev threshold ({_lora_seeds_phrase(c)})"
                       if ph.get("p1_needs_realdev") and _lora_seeds_phrase(c) else
                       "; training helps a 1.5B model only with a real-dev threshold" if ph.get("p1_needs_realdev") else
                       f"; {ph['p1']}")
                    + ("; whether the look-alikes help is inconclusive, and the models we tested lean on timing words."
                       if "inconclusive" in ab else ".")))
    if r1.get("delta_f2") and r2.get("delta_f2"):
        tv = (S_.get("threshold_variant") or {}).get("qwen2.5-1.5b_lora:qwen2.5-1.5b_yesno_zero")
        tf = (S_.get("threshold_free") or {}).get("qwen2.5-1.5b_lora:qwen2.5-1.5b_yesno_zero")
        a1 = ((S_.get("primary") or {}).get(P2) or {}).get("without_a1_decided")
        pv = (S_.get("prompt_variant") or {}).get("bioclinicalbert@realdev:llm_llama70b_rules_zero")
        part1 = f"LoRA vs the same Qwen ΔF2 {r1['delta_f2']['value']:+.2f}"
        if tv and _excl0(tv) <= 0 and _excl0(r1, ci="ci_bonferroni2") > 0:
            part1 += (f" (real-dev threshold; synthetic-dev {_dv(tv)}"
                      + (f"; ranking gain PR-AUC {tf['a_pr_auc']:.2f} vs {tf['b_pr_auc']:.2f} holds" if tf and _excl0(tf, "delta_pr_auc") > 0
                         else "") + ")")
        part2 = f"BERT vs Llama-70B {r2['delta_f2']['value']:+.2f}"
        extra = [f"{_dv(a1)} without A1-decided labels" if a1 and _excl0(a1) == _excl0(r2, ci="ci_bonferroni2") != 0 else "",
                 f"{_dv(pv)} with our rules in Llama's prompt" if pv and _excl0(pv) == _excl0(r2, ci="ci_bonferroni2") != 0 else ""]
        extra = [x for x in extra if x]
        if extra:
            part2 += " (" + "; ".join(extra) + ")"
        pts.append(("Pre-registered: ", part1 + " · " + part2 + "."))
    if ab:
        rd = _cmp(ABLATION_KEY)
        lead = f"BERT with vs without: {_dv(rd)} at the real-dev threshold " if rd.get("delta_f2") else ""
        pts.append(("Look-alikes (exploratory): ", lead + ab + "; the three models we tested (BERT, LoRA, untrained Qwen) lean on "
                                                               "timing words that real plans rarely use."))
    syn = [c.m(k, "test_id@llm60", "f2") or c.m(k, "test_id", "f2") for k in ("bioclinicalbert", "qwen2.5-1.5b_lora")]
    real = [c.m(k, "real_test", "f2") for k in ("bioclinicalbert@realdev", "qwen2.5-1.5b_lora@realdev")]
    if None not in syn + real:
        pts.append(("Synthetic → real gap: ", f"BERT and LoRA score F2 {min(syn):.2f}–{max(syn):.2f} on synthetic notes, "
                                             f"{min(real):.2f}–{max(real):.2f} on real ones"
                    + (f"; best real score: {SYS_SHORT.get(top[0], top[0])} {top[1]:.2f} (exploratory)" if top[0] in PROMPTED else "")
                    + "."))
    ss, sl = _seed_stats(c), _seed_stats(c, keys=LORA_SEED_KEYS)
    hc = _human_check()
    pts.append(("Honest status: ", "silver labels from one LLM, which also wrote the training KB and its A1 fixes (checked without "
                                   "A1-decided labels and with Llama told our rules: backup)"
                + (f"; blind human check: κ {hc['kappa_hs']:.2f} vs silver" if hc else "; blind human check pending")
                + ("; seeds: " + ", ".join(x for x in (f"BERT {ss['n']}" if ss else "", f"LoRA {sl['n']}" if sl else "LoRA 1") if x)
                   if ss or sl else "; one seed per model")
                + (f"; 60 test notes: differences below ΔF2 {_mde_text()} are likely missed (80% power)" if _mde_text()
                   else "; wide CIs with 60 test notes")
                + "; synthetic notes are easy to tell from real ones."))
    if full:
        return pts
    return _summary_points_v2(c)


def _summary_points_v2(c) -> list:
    """v2 takeaways (brief §15): data, fine-tuning (conditions), synthetic → real, look-alikes, the remaining priority."""
    P1 = "qwen2.5-1.5b_lora@realdev:qwen2.5-1.5b_yesno_zero@realdev"
    S_ = _sens()
    r1 = _cmp(P1)
    pts = []
    keep = (c.final.get("overall") or {}).get("keep")
    pts.append(("Data: ", (f"{keep:,} controlled synthetic consult notes" if keep else "Controlled synthetic consult notes")
                + " with labels planted before the text, for post-discharge recommendation extraction; LLM-based QA only so far."))
    tv = (S_.get("threshold_variant") or {}).get("qwen2.5-1.5b_lora:qwen2.5-1.5b_yesno_zero")
    zero = c.m("qwen2.5-1.5b_yesno_zero@realdev", "real_test", "pr_auc")
    prs = [c.m(k, "real_test", "pr_auc") for k in LORA_SEED_KEYS]
    rank_all = zero is not None and None not in prs and all(x > zero for x in prs)
    seeds = _lora_seeds_phrase(c)
    if r1.get("delta_f2"):
        pts.append(("Fine-tuning (same 1.5B Qwen): ", ("better ranking in every seed; " if rank_all else "")
                    + "higher F2 at real-dev cut-offs (" + (seeds.split(";")[0] if seeds else f"ΔF2 {r1['delta_f2']['value']:+.2f}")
                    + ")" + (f", but not with synthetic-dev cut-offs ({_dv(tv)})" if tv and _excl0(tv) <= 0 else "")
                    + ". No significant difference from the large prompted LLMs; BERT is below Llama-70B."))
    syn = [c.m(k, "test_id@llm60", "f2") or c.m(k, "test_id", "f2") for k in ("bioclinicalbert", "qwen2.5-1.5b_lora")]
    real = [c.m(k, "real_test", "f2") for k in ("bioclinicalbert@realdev", "qwen2.5-1.5b_lora@realdev")]
    if None not in syn + real:
        pts.append(("Synthetic → real: ", f"F2 {min(syn):.2f}–{max(syn):.2f} on synthetic vs {min(real):.2f}–{max(real):.2f} on real "
                                          "notes (labels, prevalence, style and cut-offs also differ)."))
    rd = _cmp(ABLATION_KEY)
    if rd.get("delta_f2"):
        pts.append(("Look-alikes: ", f"hypothesis not supported at the real-dev cut-off (ΔF2 {_dv(rd)}); threshold-dependent and "
                                     "not size-matched → controlled ablation planned." if _excl0(rd) == -1 else
                    f"no conclusion yet (ΔF2 {_dv(rd)}) → controlled ablation planned."))
    hc = _human_check()
    pts.append(("Main remaining priority: ", ("independent human evaluation" + (f" (blind check κ {hc['kappa_hs']:.2f} vs silver)" if hc else
                                                                               " is pending")
                                              + ". All real-note results are against silver labels from one LLM, and the test notes "
                                                "were already scored once → exploratory.")))
    return pts


def s_summary(d, c):
    s = d.content_slide("Takeaways and what we would like feedback on", None, None)
    d.card(s, 0.65, 1.8, 6.7, 5.15, "What the evidence says so far", None, fill=D.PANEL)
    pts = _summary_points(c)
    d.bullets(s, 0.85, 2.3, 6.3, 4.6, pts, size=12 if len(pts) > 4 else 13, gap=5)
    d.card(s, 7.55, 1.8, 5.1, 5.15, "Questions for the lecturer", None, fill=D.PANEL_TEAL, border=D.BORDER_TEAL)
    d.bullets(s, 7.75, 2.3, 4.7, 4.55, [
        "Is MTSamples with LLM silver labels, partly human-verified (hybrid gold–silver), an acceptable test set, or should we "
        "annotate all 60 test notes fully?",
        "Should the IN-HOSPITAL PLAN boundary be part of the core task or reported separately?",
        "Which matters more for the final: Stage 2 (omissions) or deeper Stage 1 ablations?",
        "Is a 60-note real test set enough if we report bootstrap CIs and per-group results?"], size=14, gap=9)
    d.notes(s, "Close with the research question and the plan; invite feedback on the four questions. Every number on this slide is "
               "read from results/metrics (comparisons_real_test.json, sensitivity_real_test.json) and "
               "results/error_analysis/shortcut_test_dev.json.")


def s_stage2_backup(d, c):
    L = ROOT / "data" / "synthetic" / "v1" / "letters"
    summ = json.loads((L / "letters_summary.json").read_text()) if (L / "letters_summary.json").exists() else None
    s = d.content_slide("Backup — Stage 2 (optional) pilot: letters with planted omissions",
                        "Synthetic pilot letters; automatic lexical/number checks only; detectors only if Stage 1 is on schedule." if summ else
                        "Planned: the letters pilot runs after the Stage-1 experiments.", "Backup")
    if not summ:
        d.text(s, 0.7, 2.0, 11, 0.5, "[pending: Stage 2 letters pilot]", size=14, color=D.GREY)
        return
    rows = [json.loads(l) for l in open(L / "letters_raw.jsonl")]
    valid = [r for r in rows if r["valid"]]
    om = [it for r in valid for it in r["items"] if it["status"] == "OMITTED"]
    pr = [it for r in valid for it in r["items"] if it["status"] == "PRESERVED"]
    tab = [["Pilot", "Value"],
           ["Notes used (eval splits first, then train)", f"{len({r['note_id'] for r in rows}):,}"],
           ["Letters written (complete + omission variant)", f"{len(rows):,}"],
           ["Letters passing the automatic check", f"{len(valid):,} ({100 * len(valid) / max(1, len(rows)):.0f}%)"],
           ["Source notes with both variants passing", f"{_both_variants(rows):,}"],
           ["(recommendation, letter) pairs in valid letters", f"{len(om) + len(pr):,}"],
           ["… of which OMITTED", f"{len(om):,} ({100 * len(om) / max(1, len(om) + len(pr)):.0f}%)"]]
    wname = {"gemma-4-26b-a4b": "Gemma-4 26B", "gpt-oss-120b": "gpt-oss-120B", "qwen3.6-35b-a3b": "Qwen3.6 35B"}
    for w, v in sorted(summ.get("valid_by_writer", {}).items()):
        tab.append([f"Valid letters by writer: {wname.get(w, w)}", v])
    d.table(s, 0.65, 1.8, 6.0, tab, col_w=[4.3, 1.7], font=11, row_h=0.45, bold_first_col=False, align=["l", "c"])
    d.rect(s, 6.9, 1.8, 5.75, 4.4, fill=D.PANEL)
    d.text(s, 7.05, 1.88, 5.5, 0.3, "HOW THE LABELS ARE KNOWN", size=11, bold=True, color=D.TEAL)
    d.bullets(s, 7.05, 2.2, 5.5, 3.9, [
        ("Writer ≠ note generator: ", "a different LLM family writes each letter (Gemma ↔ gpt-oss)."),
        ("By construction: ", "the omission variant is told to leave out 1–2 critical recommendations; the complete variant must keep all."),
        ("Automatic check, not validation: ", "every number of a PRESERVED recommendation must appear in the letter; an OMITTED one "
                                              "must not co-occur (entity + distinctive numbers) in any sentence; failures are dropped. "
                                              "Lexical and numeric only, not a semantic or clinical check."),
        ("Noise on purpose: ", "both variants copy 2–3 look-alike items (history, in-hospital) — the real failure mode."),
        ("Next: ", "omission detectors — embedding match, LLM judge, fine-tuned cross-encoder — scored by omission recall and false alarms.")],
        size=11.5, gap=5)
    d.notes(s, f"Quote if asked: {len(valid):,} of {len(rows):,} letters valid ({100 * len(valid) / max(1, len(rows)):.0f}%); "
               f"{len(om):,} of {len(om) + len(pr):,} pairs omitted ({100 * len(om) / max(1, len(om) + len(pr)):.0f}%). "
               f"{_both_variants(rows):,} source notes have both the complete and the omission letter passing. "
               "Source: data/synthetic/v1/letters/letters_summary.json and letters_raw.jsonl (python -m consulttrace.gen.letters). "
               "Stage 2 stays optional, as in the approved proposal: it runs only if Stage 1 is on schedule.")


def _both_variants(rows: list) -> int:
    """v2: source notes whose complete AND omission letters both pass the automatic check."""
    ok: dict = {}
    for r in rows:
        ok.setdefault(r["note_id"], {})[r["variant"]] = r["valid"] in (True, "True", "true", 1)
    return sum(1 for v in ok.values() if v.get("complete") and v.get("omission"))


MAIN = (s_show_it, s_real_preproc, s_dataset, eda_slides, s_baselines, s_results_table, s_rq, s_ablation, s_class_group, s_errors,
        s_examples, s_plan, s_summary)
BACKUP = (s_results_full, s_rq_all, s_sensitivity, s_rq_robustness, s_subtype_backup, s_pr_backup, s_stage2_backup)


def add_slides(d, c, extra_backups=()) -> None:
    for fn in MAIN:
        d.key = fn.__name__
        fn(d, c)
    d.backup = True  # backup slides: no minimum-size warnings
    for fn in BACKUP + tuple(extra_backups):
        d.key = fn.__name__
        fn(d, c)
    d.key = None
