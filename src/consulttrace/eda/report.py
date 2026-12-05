"""Self-contained, print-friendly HTML report (figures embedded as base64) + dataset card + key findings."""
from __future__ import annotations

import base64
import collections
import datetime as dt
from pathlib import Path

import pandas as pd

from consulttrace.eda import style as S
from consulttrace.eda.context import Ctx
from consulttrace.eda.data import SPLIT_ORDER
from consulttrace.eda.util import Section, esc, html_table, num, pct

SPLIT_PURPOSE = {"train": "training (Gemma-4 + gpt-oss, balanced per archetype)", "dev": "model selection / thresholds (synthetic)",
                 "test_id": "in-distribution test (unseen archetypes)", "test_ood_generator": "generator-shift test (held-out Qwen3.6 family, test_id archetypes)",
                 "test_ood_specialty": "specialty-shift test (infectious disease, psychiatry)", "real_dev": "real-data development (thresholds, error analysis)",
                 "real_test": "real-data test (final evaluation only)"}


def splits_table(ctx: Ctx) -> pd.DataFrame:
    d = ctx.d
    rows = []
    for sp in SPLIT_ORDER:
        sc = d.scen[d.scen["split"] == sp]
        k = d.notes[(d.notes["split"] == sp) & d.notes["kept"]]
        s = ctx.syn[ctx.syn["split"] == sp]
        rows.append({"split": sp, "name": S.split_name(sp, short=False), "source": "synthetic", "notes planned": len(sc),
                     "notes generated": int((d.notes["split"] == sp).sum()),
                     "notes kept": len(k), "statements": len(s), "CRITICAL": f"{int(s['binary'].sum()):,} ({pct(s['binary'].mean(), 1) if len(s) else 'n/a'})",
                     "generators": ", ".join(S.GENERATOR_SHORT.get(g, g) for g in sorted(set(sc["generator"]))),
                     "specialties": sc["specialty"].nunique(), "archetypes": sc["archetype_id"].nunique(), "used for": SPLIT_PURPOSE[sp]})
    rn = d.real_notes
    for sp in ("real_dev", "real_test"):
        s = ctx.real[ctx.real["split"] == sp]
        rows.append({"split": sp, "name": S.split_name(sp, short=False), "source": "real (MTSamples)", "notes planned": int((rn["split"] == sp).sum()),
                     "notes generated": "–",
                     "notes kept": int((rn["split"] == sp).sum()), "statements": len(s),
                     "CRITICAL": f"{int(s['binary'].sum()):,} ({pct(s['binary'].mean(), 1)})", "generators": "human (transcribed dictation)",
                     "specialties": rn.loc[rn["split"] == sp, "specialty"].nunique(), "archetypes": "–", "used for": SPLIT_PURPOSE[sp]})
    return pd.DataFrame(rows)


def _license(repo: str) -> str:
    p = Path.home() / ".cache" / "huggingface" / "hub" / f"models--{repo.replace('/', '--')}" / "snapshots"
    for readme in sorted(p.glob("*/README.md")) if p.exists() else []:
        for line in readme.read_text(encoding="utf-8", errors="ignore").splitlines()[:40]:
            if line.strip().lower().startswith("license:"):
                return line.split(":", 1)[1].strip()
    return "see model card"


def dataset_card(ctx: Ctx) -> pd.DataFrame:
    d = ctx.d
    gens = d.models_cfg.get("generators", {})
    used = ["gemma-4-26b-a4b", "gpt-oss-120b", "qwen3.6-35b-a3b"]
    lic = "; ".join(f"{g}: {_license(gens[g]['repo'])} (model card of {gens[g]['repo']})" for g in used if g in gens)
    rl = ctx.real["type"].value_counts()
    sl = ctx.syn["type"].value_counts() if len(ctx.syn) else pd.Series(dtype=int)
    kept = d.notes["kept"].sum()
    rs = ctx.stats.get("realism", {})
    c2 = rs.get("c2st", {}).get("note_tfidf_vs_real80", {}).get("auc")
    bal = ctx.stats.get("bias_balance", {}).get("class_balance", {})
    ag = ctx.stats.get("label_quality", {}).get("real_agreement", {})
    sd = ctx.stats.get("sanity", {}).get("section_defect", {})
    au = ctx.stats.get("label_quality", {}).get("audit", {}).get("summary", {})
    ipr = ctx.stats.get("bias_balance", {}).get("inpatient_plan_per_critical", {})
    lim_s = [f"notes are {pct(1 - rs['length']['synthetic']['median'] / rs['length']['real (80 annotated)']['median'], 0)} shorter than real consults" if rs.get("length", {}).get("synthetic", {}).get("median") else None,
             f"easily distinguishable from real notes (C2ST AUC {c2:.2f})" if c2 else None,
             f"CRITICAL share {pct(bal.get('synthetic', {}).get('overall', {}).get('share'), 1)} vs {pct(bal.get('real', {}).get('overall', {}).get('share'), 1)} in real notes" if bal.get("synthetic") else None,
             "explicit timing cues more frequent than in real notes",
             "labels exact by construction for planted items; unplanted statements labelled OTHER/HISTORY by rule (audit pending)" if d.audit is None else
             (f"labels exact by construction for planted items; the cross-family auditor contradicts {pct(au['binary_disagreement_rate_critical'], 1)} of planted "
              f"CRITICAL items (flagged, kept — D23)" if au else "audit applied"),
             f"{S.label_name('INPATIENT_PLAN')} under-represented ({ipr.get('synthetic', float('nan')):.2f} per CRITICAL vs {ipr.get('real_dev', float('nan')):.2f} in real dev)"
             if ipr.get("synthetic") is not None else None,
             (f"some generated headers are not recognised by the segmenter {sd.get('segmenter', '')} (section field empty for "
              f"{pct(sd.get('critical_without_section_share'), 1)} of CRITICAL statements)") if sd.get("cause_unparsed_headers") else None]
    lim_r = ["80 notes, small and specialty-skewed (descriptive per-specialty numbers only)", "MTSamples are de-identified transcription samples, "
             "not a random draw of a hospital's notes; some selected notes are admission H&Ps rather than consults "
             f"({int((d.real_notes.get('note_kind') == 'admission_hp').sum())} notes)",
             f"silver labels from two instances of the same LLM (κ {ag.get('kappa_6way', float('nan')):.3f} is an upper bound) + rule-based adjudication; human gold verification pending",
             f"{ag.get('final_uncertain', 'n/a')} statements remain uncertain"]
    rows = [
        ("Source", "Generated by the team from a controlled scenario plan (configs/generation_v1.yaml) and a hand-built clinical knowledge base "
                   f"(configs/kb/*.yaml: {d.scen['specialty'].nunique()} specialties, {d.scen['archetype_id'].nunique()} archetypes)",
         "MTSamples transcription samples (data/raw/mtsamples/mtsamples.csv; public "
                   "educational sample collection) → de-duplicated → LLM-screened → 80 inpatient specialist consults"),
        ("License / terms", "Project data; generator outputs subject to the open-weight model licences — " + lic,
         "MTSamples public samples, used for non-commercial research/education (project brief); no PHI (de-identified samples)"),
        ("Size", f"{len(d.scen):,} notes planned; {len(d.notes):,} generated{' so far' if len(d.notes) < len(d.scen) else ''}; {int(kept):,} kept "
                 f"({', '.join(f'{S.split_name(sp)} {int(((d.notes.split == sp) & d.notes.kept).sum()):,}' for sp in SPLIT_ORDER)}); {len(ctx.syn):,} statements",
         f"{len(d.real_notes)} notes ({(d.real_notes['split'] == 'real_dev').sum()} dev / {(d.real_notes['split'] == 'real_test').sum()} test); {len(ctx.real):,} statements"),
        ("Unit and labels", "Statement (sentence or list item, shared segmenter). 6-way label (CRITICAL + 5 non-critical types), binary CRITICAL, "
                            "6 CRITICAL subtypes; labels by construction (planted items) — " + ", ".join(f"{S.label_name(k)} {int(sl.get(k, 0)):,}" for k in S.LABEL_ORDER),
         "Same unit and label set (guidelines v1.2) — " + ", ".join(f"{S.label_name(k)} {int(rl.get(k, 0)):,}" for k in S.LABEL_ORDER)),
        ("Generation / annotation", "Scenario sampler fixes specialty, archetype, 2–4 critical items, 3–6 look-alike distractors, placement, phrasing and "
                                    "style → local LLM writes the note (prompt note_v3, MLX) → deterministic validation (≤3 attempts) → KB label corrections "
                                    "→ cross-family audit (gpt-oss audits Gemma/Qwen, Gemma audits gpt-oss; unplanted post-discharge sentences deleted, "
                                    "disagreements flagged) → kept",
         "Two independent LLM annotators (A, B; guidelines v1.1) → adjudication of disagreements/uncertain + consistency sweep (v1.2) → silver; "
         "team verification → gold (pending)"),
        ("Splits", "Archetype-disjoint Syn. train / Syn. dev / Syn. test (test_id); Held-out writer = Qwen3.6, a third model family (test_ood_generator); "
                   "Held-out specialties = infectious disease, psychiatry (test_ood_specialty); all fixed before generation",
         "Stratified Real dev (20 notes) / Real test (60 notes) by specialty group × has-post-discharge-recommendation"),
        ("Known limitations", "; ".join(x for x in lim_s if x), "; ".join(lim_r)),
    ]
    return pd.DataFrame(rows, columns=["", "Synthetic ConsultTrace v1", "Real MTSamples-80"])


def key_findings(ctx: Ctx) -> list[str]:
    st = ctx.stats
    out = []
    IHP = S.label_name("INPATIENT_PLAN")
    try:
        t = st["sanity"]["totals"]
        fbg = st["sanity"].get("funnel_by_generator", {})
        if ctx.d.final is not None and fbg:
            out.append(f"<b>Pipeline:</b> {num(t['planned'])} planned → {num(t['generated'])} generated → {num(t['passed checks'])} pass every deterministic "
                       f"check → {num(t['audited'])} audited → <b>{num(t['kept'])} kept</b> ({pct(fbg['all']['kept_share_of_planned'], 1)}); "
                       + ", ".join(f"{S.GENERATOR_SHORT.get(g, g)} {v['kept']}/{v['planned']}" for g, v in fbg.items() if g != "all")
                       + f"; first-attempt pass rate {pct(st['sanity']['first_attempt_pass_rate'], 0)}.")
        else:
            fr = collections.Counter()
            for g in st["sanity"].get("attempts", {}).values():
                fr.update(g.get("fail_reasons", {}))
            why = {"found": "a planted sentence was paraphrased", "aligned": "a planted sentence was merged with other text",
                   "parse_ok": "the output format broke", "no_collision": "two items share a statement", "no_label_leak": "label names leaked",
                   "length_ok": "the note length was off"}
            top = [why.get(k, k) for k, _ in fr.most_common(2)]
            out.append(f"<b>Pipeline:</b> {num(t['generated'])} of {num(t['planned'])} planned synthetic notes generated so far, {num(t['passed checks'])} pass every "
                       f"deterministic check ({pct(st['sanity']['first_attempt_pass_rate'], 0)} first-attempt pass rate)"
                       + (f"; most rejections: {' / '.join(top)}." if top else "."))
    except KeyError:
        pass
    au = st.get("label_quality", {}).get("audit", {})
    sm, rc = au.get("summary"), au.get("recount", {})
    if sm:
        out.append(f"<b>Label quality (audit + KB):</b> the cross-family auditor contradicts {pct(sm['binary_disagreement_rate_critical'], 1)} of "
                   f"{num(sm['judged_critical'])} planted CRITICAL items and {pct(sm['binary_disagreement_rate_noncritical'], 2)} of {num(sm['judged_noncritical'])} "
                   "non-critical ones"
                   + (f" ({pct(rc['kb_corrected_share_of_critical_disagreements'], 0)} of the CRITICAL disagreements are KB-corrected relabels; "
                      f"{pct(rc['critical_original']['rate'], 1)} on original items)" if rc.get("critical_original") else "")
                   + f" — flagged, not removed (D23); {sm['deleted_sentences']} unplanted post-discharge sentences deleted in {sm['repaired_notes']} notes, "
                   f"{sm['kb_relabelled_statements']} statements relabelled by KB corrections, {sm['retyped_inpatient_plan']} retyped {IHP}.")
    r = st.get("realism", {})
    if r.get("length", {}).get("synthetic", {}).get("median"):
        L = r["length"]
        out.append(f"<b>Realism – length:</b> synthetic notes median {L['synthetic']['median']:.0f} words vs {L['real (80 annotated)']['median']:.0f} real "
                   f"({pct(1 - L['synthetic']['median'] / L['real (80 annotated)']['median'], 0)} shorter) and {r['statements_per_note']['synthetic']['median']:.0f} vs "
                   f"{r['statements_per_note']['real (80 annotated)']['median']:.0f} statements per note.")
    c = r.get("c2st", {})
    if c.get("note_tfidf_vs_real80", {}).get("auc") is not None:
        pur = r.get("embedding", {}).get("neighbour_purity", {}).get("real")
        out.append(f"<b>Realism – C2ST:</b> a TF-IDF classifier separates synthetic from real notes with AUC {c['note_tfidf_vs_real80']['auc']:.2f} "
                   f"(plan-section statements {c.get('plan_statements_tfidf_vs_real80', {}).get('auc', float('nan')):.2f})"
                   + (f"; {pct(pur, 0)} of a real note's embedding neighbours are real" if pur is not None else "")
                   + "; synthetic results cannot stand in for real ones.")
    b = st.get("bias_balance", {})
    if b.get("class_balance", {}).get("synthetic"):
        cb = b["class_balance"]
        rd = cb["real"].get("real_dev", {})
        out.append(f"<b>Balance:</b> {pct(cb['synthetic']['overall']['share'], 1)} of synthetic statements are CRITICAL vs {pct(cb['real']['overall']['share'], 1)} "
                   f"({cb['real']['overall']['pos']}/{cb['real']['overall']['n']:,}) in real notes and {pct(rd.get('share'), 1)} in real dev — a "
                   f"{cb['ratio_synthetic_to_real_share']:.1f}× prior shift; thresholds are set on real dev.")
        ip = b["inpatient_plan_per_critical"]
        out.append(f"<b>Distractor mix:</b> real dev notes have {ip.get('real_dev', float('nan')):.2f} {IHP} statements per CRITICAL one (all 80 real notes "
                   f"{ip['real']:.2f}), synthetic notes {ip.get('synthetic', float('nan')):.2f} — the commonest real look-alike is under-represented; "
                   f"MED_START is {pct(b['subtype_mix']['real · 80 notes (descriptive)'].get('MED_START', 0), 0)} of real positives.")
    lk = st.get("leakage", {})
    cu = lk.get("cue_words", {})
    if cu.get("synthetic"):
        rd = cu.get("real_dev", {})
        out.append(f"<b>Shortcut risk:</b> {pct(cu['synthetic']['post_discharge_cue_share_of_critical'], 0)} of synthetic CRITICAL statements carry an explicit "
                   f"'after discharge'/'outpatient' cue vs {pct(rd.get('post_discharge_cue_share_of_critical'), 0)} in real dev "
                   f"({pct(cu['real']['post_discharge_cue_share_of_critical'], 0)} over all 80 real notes); in-hospital cues mark "
                   f"{pct(cu['synthetic']['inpatient_cue_share_of_inpatient_plan'], 0)} of synthetic vs {pct(rd.get('inpatient_cue_share_of_inpatient_plan'), 0)} "
                   f"of real-dev {IHP} statements.")
    pr = lk.get("shortcut_probes", {})
    if pr.get("results"):
        R = pr["results"]
        out.append(f"<b>Shortcut probes{' (provisional)' if pr.get('provisional') else ' (fit on Syn. train)'}:</b> section alone AUC "
                   f"{R['section only'].get('synthetic dev', {}).get('auc', float('nan')):.2f} on Syn. dev / {R['section only'].get('real dev', {}).get('auc', float('nan')):.2f} on Real dev; "
                   f"all non-lexical cues {R['all non-lexical cues'].get('synthetic dev', {}).get('auc', float('nan')):.2f} / {R['all non-lexical cues'].get('real dev', {}).get('auc', float('nan')):.2f}.")
    so = lk.get("split_overlaps", {})
    if so:
        unexpected = sum(v for k, v in so["archetype_overlaps"].items() if k != "test_id|test_ood_generator")
        kbo = so.get("kb_content_overlap_with_train", {})
        sh = lk.get("shared_statements", {})
        crit_shared = sum(v.get("exact_critical_n", 0) for k, v in sh.items() if k != "synthetic->real")
        out.append(f"<b>Leakage:</b> {unexpected} archetypes shared between train/dev/test; {crit_shared} CRITICAL statements shared verbatim across synthetic splits"
                   + (f"; {pct(kbo['dev']['share'], 1)} of Syn. dev items reuse a train KB string (max over splits {pct(max(v['share'] for v in kbo.values()), 1)})"
                      if kbo.get("dev") else "") + ".")
    s = st.get("sanity", {})
    miss = [m for m in s.get("missing", []) if m["dataset"] == "synthetic (kept)" and m["field"].startswith("section header of CRITICAL")]
    sd = s.get("section_defect", {})
    if miss and miss[0]["share"] > 0.02:
        cause = ("because generators wrote headers the segmenter does not parse" if sd.get("cause_unparsed_headers") else
                 "— sentences before the first header (e.g. a letter's opening paragraph)")
        out.append(f"<b>Section field:</b> {pct(miss[0]['share'], 1)} of synthetic CRITICAL statements have no section {cause} "
                   f"(segmenter {sd.get('segmenter', '?')}; real notes: 0%).")
    lq = st.get("label_quality", {}).get("real_agreement", {})
    if lq:
        out.append(f"<b>Real labels:</b> two LLM annotators agree at κ {lq['kappa_6way']:.3f} (6-way) / {lq['kappa_binary']:.3f} (binary), CRITICAL positive agreement "
                   f"{lq['critical_positive_agreement']:.3f} — an upper bound (same model); {lq['final_uncertain']} statements remain uncertain.")
    dd = st.get("difficulty", {})
    ov = dd.get("overall", [])
    ref = dd.get("reference_rule")
    rule = {o["eval_set"]: o for o in ov if o["model"] == ref}
    if rule:
        from consulttrace.eda.difficulty import fig_models
        rdev = {o["model"]: o for o in ov if o["eval_set"] == "real dev"}
        cur = [rdev[m] for m in fig_models(set(rdev), "real_dev") if m != ref and not rdev[m].get("reference_rule")]
        out.append(f"<b>Difficulty (dev only):</b> {dd.get('reference_rule_name', ref)} reaches " + "; ".join(
            f"{k}: recall {pct(v['recall'], 0)}, precision {pct(v['precision'], 0)}, FP rate {pct(v['fp_rate'], 1)}" for k, v in rule.items())
            + ("; on real dev " + ", ".join(f"{o['system']} FP rate {pct(o['fp_rate'], 1)} at recall {pct(o['recall'], 0)}" for o in cur) if cur else "")
            + " — the remaining errors sit on in-plan look-alikes.")
    return out


CSS = f"""
@page {{ size: A4; margin: 14mm 12mm; }}
* {{ box-sizing: border-box; }}
body {{ font-family: {S.HTML_FONT_STACK}; color: {S.NAVY}; background: #fff; margin: 0; font-size: 14.5px; line-height: 1.5; }}
main {{ max-width: 1120px; margin: 0 auto; padding: 28px 30px 60px; }}
header.top {{ border-bottom: 3px solid {S.TEAL}; padding-bottom: 14px; margin-bottom: 18px; }}
.kicker {{ font-variant: small-caps; letter-spacing: .08em; color: {S.TEAL}; font-weight: 700; font-size: 13px; }}
h1 {{ font-size: 30px; margin: 4px 0 6px; color: {S.NAVY}; }}
h2 {{ font-size: 23px; margin: 34px 0 10px; padding-top: 8px; border-top: 1px solid {S.BORDER}; color: {S.NAVY}; }}
h2 .num {{ display: inline-block; width: 34px; height: 34px; line-height: 34px; text-align: center; border-radius: 50%; background: {S.TEAL};
          color: #fff; font-size: 17px; margin-right: 10px; vertical-align: 2px; }}
h2 .q {{ color: {S.SLATE}; font-weight: 400; font-size: 17px; }}
h3 {{ font-size: 17px; margin: 18px 0 6px; color: {S.DARK}; }}
h4 {{ margin: 0 0 6px; font-variant: small-caps; letter-spacing: .06em; color: {S.TEAL}; font-size: 14px; }}
p.sub {{ color: {S.SLATE}; margin: 0; }}
.status {{ display: inline-block; background: {S.PANEL_TEAL}; border: 1px solid {S.BORDER_TEAL}; color: {S.DARK}; border-radius: 6px; padding: 2px 9px; margin: 6px 6px 0 0; font-size: 13px; }}
.status.warn {{ background: #FBF3E4; border-color: #EFD9AE; }}
.grid2 {{ display: grid; grid-template-columns: 1fr 1fr; gap: 14px; }}
.box {{ background: {S.PANEL}; border: 1px solid {S.BORDER}; border-radius: 8px; padding: 12px 16px; margin: 10px 0; }}
.box.teal {{ background: {S.PANEL_TEAL}; border-color: {S.BORDER_TEAL}; }}
.box.decide {{ background: #fff; border: 2px solid {S.TEAL}; }}
.box ul {{ margin: 4px 0 0 18px; padding: 0; }} .box li {{ margin: 3px 0; }}
figure {{ margin: 14px 0; page-break-inside: avoid; break-inside: avoid; }}
figure img {{ width: 100%; border: 1px solid {S.BORDER}; border-radius: 6px; }}
figcaption {{ color: {S.SLATE}; font-size: 13px; margin-top: 4px; }}
table.tbl {{ border-collapse: collapse; width: 100%; font-size: 12.5px; margin: 6px 0 12px; }}
table.tbl th {{ background: {S.PANEL_TEAL}; color: {S.NAVY}; text-align: left; padding: 5px 7px; border-bottom: 2px solid {S.BORDER_TEAL}; }}
table.tbl td {{ padding: 4px 7px; border-bottom: 1px solid {S.BORDER}; vertical-align: top; }}
table.tbl caption {{ text-align: left; color: {S.SLATE}; font-size: 12.5px; padding: 3px 0; }}
table.card td:first-child {{ font-weight: 700; color: {S.DARK}; width: 13%; }}
details {{ margin: 8px 0; }} summary {{ cursor: pointer; color: {S.TEAL}; font-weight: 600; }}
.note {{ white-space: pre-wrap; font-size: 13px; line-height: 1.55; background: #fff; border: 1px solid {S.BORDER}; border-left: 4px solid {S.TEAL};
        border-radius: 6px; padding: 12px 14px; font-family: {S.HTML_FONT_STACK}; }}
.note.real {{ border-left-color: {S.NAVY}; }}
.meta {{ color: {S.SLATE}; font-size: 12.5px; margin: 4px 0; }}
.st {{ border-radius: 3px; padding: 0 2px; }}
.st sup {{ font-size: 9.5px; font-weight: 700; margin-left: 2px; letter-spacing: .02em; }}
.st.planted {{ box-shadow: inset 0 -2px 0 rgba(18,37,56,.35); }}
.st.unc {{ outline: 2px dashed {S.SLATE}; outline-offset: 1px; }}
.pill {{ border-radius: 10px; padding: 1px 7px; font-size: 11.5px; white-space: nowrap; }}
""" + "".join(
    f".t-{t} {{ background: {c}2E; }} .t-{t} sup {{ color: {c}; }} .pill.t-{t} {{ background: {c}26; color: {S.NAVY}; border: 1px solid {c}; }}\n"
    for t, c in S.LABEL_COLORS.items()) + f"""
.legend .st {{ margin-right: 4px; }}
nav.toc {{ columns: 2; font-size: 13.5px; background: {S.PANEL}; border: 1px solid {S.BORDER}; border-radius: 8px; padding: 10px 18px; }}
nav.toc a {{ color: {S.DARK}; text-decoration: none; }} nav.toc a:hover {{ color: {S.TEAL}; }}
ol.findings li {{ margin: 5px 0; }}
.small {{ font-size: 12.5px; color: {S.SLATE}; }}
@media print {{ body {{ font-size: 11.5px; }} main {{ padding: 0; max-width: none; }} h2 {{ page-break-before: auto; }}
               .box, figure, table {{ page-break-inside: avoid; }} details {{ display: block; }} details > summary {{ display: none; }}
               a {{ color: inherit; text-decoration: none; }} }}
"""


def flow_html(ctx: Ctx) -> str:
    """Two data-flow diagrams (synthetic and real) with the live counts at every step."""
    from consulttrace import kb as kbmod
    d = ctx.d
    kbs = kbmod.load_all()
    n_arch = sum(len(k["archetypes"]) for k in kbs.values())
    n_crit = sum(len(a["critical"]) for k in kbs.values() for a in k["archetypes"])
    n_dist = sum(len(a["distractors"]) for k in kbs.values() for a in k["archetypes"])
    tot = ctx.stats.get("sanity", {}).get("totals", {})
    au = ctx.stats.get("label_quality", {}).get("audit", {}).get("summary")
    done = int(tot.get("generated", 0)) >= len(d.scen)
    syn = [("Knowledge base", f"{len(kbs)} specialties · {n_arch} archetypes · {n_crit:,} critical + {n_dist:,} distractor candidates"),
           ("Scenario plan", f"{len(d.scen):,} notes; labels, placement, phrasing and style fixed before any text"),
           ("Local LLM generation", f"{int(tot.get('generated', 0)):,} notes{'' if done else ' so far'} (Gemma-4, gpt-oss-120b; Qwen3.6 = held-out writer)"),
           ("Deterministic validation", f"{int(tot.get('passed checks', 0)):,} pass (≤3 attempts)"
            + (f"; KB corrections: {au['kb_relabelled_statements']} statements relabelled, {sum(au['kb_excluded_notes'].values())} notes excluded" if au else "")),
           ("Cross-family audit", "pending" if d.audit is None else
            f"{d.audit['note_id'].nunique():,} notes audited" + (f"; {au['deleted_sentences']} sentences deleted, {au['excluded_unplanted_critical']} notes excluded, "
                                                                 f"{pct(au['binary_disagreement_rate_critical'], 1)} CRITICAL disagreements flagged" if au else "")),
           ("Kept data", f"{int(tot.get('kept', 0)):,} notes · {len(ctx.syn):,} statements · {int(ctx.syn['binary'].sum()) if len(ctx.syn) else 0:,} CRITICAL")]
    ms = d.mts_stats
    ag = ctx.stats.get("label_quality", {}).get("real_agreement", {})
    adj = ctx.stats.get("label_quality", {}).get("adjudication", {})
    real = [("MTSamples CSV", f"{ms['csv_rows']:,} rows → {ms['unique_transcriptions']:,} unique texts"),
            ("Consult screening", f"{ms['consult_like']} consult-like → {ms['candidates']} candidates → {len(d.real_notes)} selected"),
            ("Two LLM annotators", f"κ {ag.get('kappa_6way', float('nan')):.3f} (6-way), {ag.get('n', 0):,} statements"),
            ("Adjudication (v1.2)", f"{adj.get('n_adjudicated', 0)} statements decided"),
            (f"{d.real_label_set.capitalize()} labels", f"{len(ctx.real):,} statements · {int(ctx.real['binary'].sum())} CRITICAL · {d.provenance.get('segmenter_version')}"),
            ("Gold (team check)", "done — gold labels in use" if d.real_label_set == "gold" else "pending")]

    def row(title, steps, color):
        cells = "".join(f'<div class="fstep" style="border-top:4px solid {color}"><div class="ft">{esc(a)}</div><div class="fd">{esc(b)}</div></div>'
                        + ('<div class="farrow">→</div>' if i < len(steps) - 1 else "") for i, (a, b) in enumerate(steps))
        return f'<div class="flowtitle">{esc(title)}</div><div class="flow">{cells}</div>'
    return row("Synthetic data (labels by construction)", syn, S.TEAL) + row("Real data (evaluation)", real, S.NAVY)


CSS_FLOW = f"""
.flowtitle {{ font-variant: small-caps; letter-spacing: .06em; color: {S.TEAL}; font-weight: 700; margin: 12px 0 4px; }}
.flow {{ display: flex; align-items: stretch; gap: 4px; }}
.fstep {{ flex: 1; background: {S.PANEL}; border: 1px solid {S.BORDER}; border-radius: 6px; padding: 7px 8px; font-size: 12px; }}
.fstep .ft {{ font-weight: 700; color: {S.NAVY}; margin-bottom: 3px; }} .fstep .fd {{ color: {S.DARK}; }}
.farrow {{ align-self: center; color: {S.GREY}; font-size: 18px; }}
"""


def _img(path: Path) -> str:
    return "data:image/png;base64," + base64.b64encode(path.read_bytes()).decode()


def _section_html(sec: Section, fig_dir: Path) -> str:
    h = [f'<section id="obj{sec.number}"><h2><span class="num">{sec.number}</span>{esc(sec.title)} <span class="q">— {esc(sec.question)}</span></h2>']
    h.append('<div class="grid2"><div class="box"><h4>What we checked</h4><ul>' + "".join(f"<li>{esc(x)}</li>" for x in sec.checked) + "</ul></div>")
    h.append('<div class="box teal"><h4>Result</h4><ul>' + "".join(f"<li>{esc(x)}</li>" for x in sec.results) + "</ul></div></div>")
    for i, f in enumerate(sec.figures, 1):
        p = fig_dir / Path(f["file"]).name
        h.append(f'<figure><img alt="{esc(f["title"])}" src="{_img(p)}"><figcaption><b>Figure {sec.number}.{i}</b> ({esc(f["name"])}.png) — '
                 f'{esc(f["caption"])}</figcaption></figure>')
    h.append('<div class="box"><h4>Interpretation</h4><ul>' + "".join(f"<li>{esc(x)}</li>" for x in sec.interpretation) + "</ul></div>")
    h.append('<div class="box decide"><h4>What we learned → what we changed in the solution</h4><ul>'
             + "".join(f"<li><b>Learned:</b> {esc(x)}</li>" for x in sec.learned) + "".join(f"<li>{esc(x)}</li>" for x in sec.changed) + "</ul></div>")
    for t in sec.tables:
        h.append(f"<details><summary>{esc(t['title'])}</summary>{t['html']}</details>")
    h.append("</section>")
    return "".join(h)


def render(ctx: Ctx, sections: list[Section], ex: dict, card: pd.DataFrame, stats: dict) -> str:
    d = ctx.d
    now = dt.datetime.now().strftime("%Y-%m-%d %H:%M")
    partial = ctx.flags.get("partial")
    status = [f'<span class="status">{num(len(d.notes))} / {num(len(d.scen))} planned notes generated</span>',
              f'<span class="status">{num(int(d.notes["kept"].sum()))} kept · splits with kept notes: {", ".join(S.split_name(x) for x in d.splits_present()) or "none"}</span>',
              f'<span class="status{" warn" if d.audit is None else ""}">audit: {"pending" if d.audit is None else f"{d.audit.note_id.nunique():,} notes"}'
              f'{" · notes_final.jsonl" if d.final is not None else ""}</span>',
              f'<span class="status{" warn" if not ctx.flags.get("train_available") else ""}">train split: {"available" if ctx.flags.get("train_available") else "not generated yet → train-dependent analyses provisional"}</span>',
              f'<span class="status">real labels: {d.real_label_set}</span>']
    toc = [("summary", "Key findings"), ("card", "Dataset card and splits")] + [(f"obj{s.number}", f"{s.number}. {s.title}") for s in sections] + \
          [("examples", "Representative examples"), ("difficult", "Difficult / ambiguous samples"), ("appendix", "Appendix: provenance and methods")]
    h = ["<!DOCTYPE html><html lang='en'><head><meta charset='utf-8'><meta name='viewport' content='width=device-width, initial-scale=1'>",
         f"<title>ConsultTrace — Exploratory Data Analysis</title><style>{CSS}{CSS_FLOW}</style>",
         "<script>window.addEventListener('beforeprint',function(){document.querySelectorAll('details').forEach(function(d){d.open=true;});});</script>",
         "</head><body><main>",
         '<header class="top"><div class="kicker">ConsultTrace · LLM &amp; Its Applications (Bar-Ilan) · midterm milestone</div>',
         "<h1>Exploratory Data Analysis — synthetic consultation notes vs real MTSamples consults</h1>",
         f'<p class="sub">Generated {now} by <code>PYTHONPATH=src .venv/bin/python -m consulttrace.eda.run_all</code>; every number below is recomputed from '
         f'the data files (eda_stats.json). {"<b>Snapshot of partially generated data</b> — re-run on the final data." if partial else ""}</p>',
         "<div>" + "".join(status) + "</div></header>",
         '<nav class="toc">' + "".join(f'<div><a href="#{a}">{esc(t)}</a></div>' for a, t in toc) + "</nav>",
         '<section id="summary"><h2>Key findings</h2>' + flow_html(ctx) + '<ol class="findings">' + "".join(f"<li>{x}</li>" for x in key_findings(ctx)) + "</ol>",
         '<div class="box"><h4>Test-set policy</h4>No design decision in this report is taken on a test split. Synthetic test splits and the 60 real test '
         'notes appear only in descriptive statistics (sizes, label counts, examples) and are marked as such; realism comparisons that could steer '
         f'generation are also run against the {int((ctx.notes["source"] == "real_pool").sum())} unlabelled MTSamples consults outside the annotated set; shortcut probes '
         'are fit on Syn. train and evaluated on Syn. dev and Real dev; difficulty slices read only the dev prediction files '
         '(results/predictions/*/dev.jsonl, real_dev.jsonl) — test-split prediction files are never opened.</div></section>',
         '<section id="card"><h2>Dataset card and splits</h2>' + html_table(card, cls="tbl card"),
         "<h3>Splits</h3>" + html_table(splits_table(ctx)) + "</section>"]
    for sec in sections:
        h.append(_section_html(sec, d.paths.fig_dir))
    h.append('<section id="examples"><h2>Representative examples</h2>' + ex["legend"])
    for e in ex["synthetic"]:
        h.append(f'<h3>Synthetic note · {esc(e["note_id"])}</h3><p class="meta">{esc(e["meta"])}</p><div class="note">{e["html"]}</div>'
                 f'<details><summary>Planned items of this scenario (labels fixed before generation)</summary>{e["items_html"]}</details>')
    for e in ex["real"]:
        h.append(f'<h3>Real note excerpt · {esc(e["note_id"])}</h3><p class="meta">{esc(e["meta"])}</p><div class="note real">{e["html"]}</div>')
    if ex["random_sample"]:
        h.append(f"<h3>Seeded random sample of statements (read by hand)</h3>{ex['random_sample']}")
    h.append("</section>")
    h.append('<section id="difficult"><h2>Difficult / ambiguous samples</h2><p class="small">Real statements whose label rests on a timing default or a '
             'guideline rule, and synthetic items whose label attachment was not exact. Real dev statements are listed first.</p>')
    for t in ex["difficult"]:
        h.append(f"<h3>{esc(t['title'])}</h3>{t['html']}")
    h.append("</section>")
    prov = stats["provenance"]
    files = pd.DataFrame(prov["files"])
    h.append('<section id="appendix"><h2>Appendix: provenance and methods</h2><div class="box"><ul>'
             f"<li>Kept-note rule: {esc(prov.get('kept_rule'))}</li><li>Stage status: {esc(prov.get('stage_status_source'))}</li>"
             f"<li>Synthetic statements: {esc(prov.get('synthetic_statements'))}</li><li>Real statements: {esc(prov.get('real_statements'))}</li>"
             f"<li>Validation recomputed in-process with {esc(prov['validator']['module'])} (source sha1 {esc(prov['validator']['source_sha1'])}); "
             f"incomplete trailing JSONL lines skipped: {esc(prov.get('skipped_partial_lines') or 'none')}</li>"
             "<li>Embeddings: sentence-transformers/all-mpnet-base-v2 on CPU, ~180-word chunks mean-pooled, cached in reports/eda/cache/.</li>"
             "<li>C2ST: TF-IDF (1–2-grams, sublinear) + class-balanced logistic regression, stratified 5-fold CV (statement level grouped by note).</li>"
             "<li>Shortcut probes: one-feature-family logistic regressions; F1 threshold fixed on the training data.</li>"
             f"<li>Names and colours: deck naming tables (consulttrace.report.deck_lib) and label palette of the slides (CRITICAL green, HISTORY red, "
             f"RULED OUT amber, {S.label_name('DONE_INPATIENT')} purple, {S.label_name('INPATIENT_PLAN')} blue, OTHER grey); real = navy, synthetic = teal; "
             "generators navy/teal/grey only (never a label hue).</li>"
             + "".join(f"<li>{esc(x)}</li>" for x in prov.get("notes", [])) + "</ul></div>"
             f"<details><summary>Input files ({len(files)})</summary>{html_table(files)}</details></section>")
    h.append("</main></body></html>")
    return "".join(h)


def readme(ctx: Ctx, figures: list[dict], stats: dict, slides: list[dict] | None = None) -> str:
    d = ctx.d
    env = "OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 TOKENIZERS_PARALLELISM=false PYTORCH_ENABLE_MPS_FALLBACK=0"
    lines = ["# ConsultTrace — EDA (reports/eda)", "",
             "Everything in this folder is produced by one command from the data files; no number is typed by hand.", "",
             "## Re-run", "", "From the repository root (the folder that contains `src/` and `data/`):", "", "```bash",
             f"{env} \\",
             "  PYTHONPATH=src .venv/bin/python -m consulttrace.eda.run_all            # full run (CPU only, ≤4 threads)",
             "PYTHONPATH=src .venv/bin/python -m consulttrace.eda.run_all --no-embeddings   # faster: skips UMAP / embedding analyses",
             "PYTHONPATH=src .venv/bin/python -m consulttrace.eda.slides             # slide figures only (figures/slides/)",
             "PYTHONPATH=src .venv/bin/python -m consulttrace.eda.difficulty         # difficulty slices only (after new dev predictions)",
             "PYTHONPATH=src .venv/bin/python -m consulttrace.eda.selftest           # exercise the notes_final / audit / predictions code paths on mock copies",
             "PYTHONPATH=src .venv/bin/python -m pytest -q tests/test_eda.py         # CPU-light checks of eda_stats keys and slide figures",
             "```", "",
             "Machine safety: CPU only (embeddings on `device=\"cpu\"`, `PYTORCH_ENABLE_MPS_FALLBACK=0`, ≤ 4 BLAS/torch threads), no LLM is loaded, "
             "peak memory ≤ 3 GB. `run_all` sets these environment defaults itself; the explicit prefix above makes them visible.", "",
             "Options: `--syn-dir` (default data/synthetic/v1), `--pred-dir` (default results/predictions), `--processed-dir` (default data/processed), "
             "`--out-dir` (default reports/eda), `--threads` (default 4). Runtime: ~2 min with a warm embedding cache (peak RSS ≈ 1.5 GB); a cold "
             "cache embeds ~6,000 note chunks on CPU (≈ 15–30 min with 4 threads on a shared machine, peak RSS ≈ 3 GB; cached afterwards).", "",
             "What the pipeline reads (in order of preference):", "",
             "* synthetic notes and stage status: `data/synthetic/v1/notes_final.jsonl` (`final_status == keep`, after validation, KB corrections and the "
             "cross-family audit) + `finalize_summary.json` + `audit/*.jsonl` → else deterministic validation recomputed in-process from "
             "`data/synthetic/v1/raw/*.jsonl` (nothing is ever written to `data/`);",
             "* synthetic statements: `data/processed/synthetic_statements.jsonl` when it covers exactly the kept notes → else rebuilt with the row "
             "builder of `consulttrace.data.build`;",
             "* model predictions: `results/predictions/<model>/dev.jsonl` and `real_dev.jsonl` only (development sets; test-split prediction files are "
             "never opened);",
             "* real: `data/processed/real_statements_gold.jsonl` if gold labels exist, else `real_statements_silver.jsonl`, plus annotation and "
             "adjudication files under `data/real/`.", "",
             "Outputs: `EDA_report.html` (self-contained, print-friendly; published as `EDA_report_public.html`, written by `python -m consulttrace.real.public_versions`), `eda_stats.json` (every number), `figures/*.png` (170 dpi), "
             "`figures/slides/*.png` (slide versions, 200 dpi), `tables/difficulty_*.csv` (slice tables for the baseline error analysis), "
             "`cache/` (embedding cache; safe to delete).", "",
             f"Snapshot of this run: {len(d.notes):,}/{len(d.scen):,} planned notes generated, {int(d.notes['kept'].sum()):,} kept; "
             f"splits with kept notes: {', '.join(S.split_name(x) for x in d.splits_present()) or 'none'}; audit {'pending' if d.audit is None else 'present'}"
             f"{'; notes_final.jsonl present' if d.final is not None else ''}; real labels: {d.real_label_set}.", "",
             "## Figures", ""]
    obj_names = {"sanity": "1 Sanity", "coverage": "2 Coverage", "realism": "3 Realism", "variability": "4 Variability", "label_quality": "5 Label quality",
                 "leakage": "6 Leakage / shortcuts", "bias_balance": "7 Bias / balance", "difficulty": "8 Difficulty"}
    lines += ["| Figure | Objective | Caption (what it shows) | Finding (title, data-driven) |", "|---|---|---|---|"]
    for f in sorted(figures, key=lambda x: x["name"]):
        lines.append(f"| `figures/{f['name']}.png` | {obj_names.get(f['objective'], f['objective'])} | {f['caption']} | {f['title'].replace('|', '/')} |")
    lines += ["", "Titles state the finding and are regenerated from the data on every run, so they stay correct when the final data arrives.", ""]
    if slides:
        lines += ["## Slide versions (figures/slides/)", "",
                  "Slide-optimised variants written by the same run (or alone: `PYTHONPATH=src .venv/bin/python -m consulttrace.eda.slides`): "
                  "no title/subtitle (the finding goes in the slide title), all text ≥ 14 pt at the native size (the deck places them at native "
                  "width), deck naming tables for splits and labels, minimal ticks, same palette and Aptos font, exact size, 200 dpi.", "",
                  "| File | Size (in) | Pixels | Smallest font | Shows |", "|---|---|---|---|---|"]
        for s in slides:
            lines.append(f"| `{s['file']}` | {s['size_in'][0]} × {s['size_in'][1]} | {s['px'][0]} × {s['px'][1]} | {s['min_font_pt']:.0f} pt | "
                         f"{s['caption'].replace('|', '/')} |")
        lines.append("")
    lines += ["## What updates automatically on a re-run", "",
              "Re-run the same command after any data change: new dev predictions in `results/predictions/` (BERT, LLMs) enter the Objective 8 "
              "tables and the slide `s_difficulty_fp` (R1 rule, TF-IDF, Bio_ClinicalBERT, Llama-70B zero-shot on real dev); gold real labels replace "
              "silver when `data/real/labels/real80_gold.jsonl` exists; a new synthetic version is read with `--syn-dir data/synthetic/v2`. Without "
              "`notes_final.jsonl` the pipeline falls back to the deterministic validation status (kept = passed checks).", "",
              "## Modules (src/consulttrace/eda/)", "",
              "| Module | Role |", "|---|---|",
              "| `run_all.py` | entry point: load → 8 objectives → examples → eda_stats.json, figures, HTML, README |",
              "| `data.py` | loads every input with explicit fallbacks; re-runs `parse_validate.validate_one` in-process |",
              "| `context.py` | shared note- and statement-level feature tables, note embeddings |",
              "| `style.py` | palette, Aptos font, figure helpers (single source of colours) |",
              "| `textfeat.py`, `embed.py`, `util.py` | text features (sections, cues, abbreviations), cached CPU embeddings, helpers |",
              "| `sanity.py` … `difficulty.py` | one module per EDA objective |",
              "| `examples.py`, `report.py` | representative / difficult samples, dataset card, HTML |",
              "| `slides.py` | slide-optimised variants of the key figures (figures/slides/) |",
              "| `selftest.py` | mock notes_final / audit / predictions (and optionally a fake train split) to test the later code paths |", ""]
    return "\n".join(lines)
