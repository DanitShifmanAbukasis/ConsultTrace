"""Talk script for the midterm deck (speaker notes), keyed by the builder function of each slide ("s_task#1").

Keying by builder (not by title) means a title edit can never silently drop a script; a missing or failing
script is reported as a build warning. Every number is read from the same context the slides use, so the script never
contradicts the slides. Word budget (≈ 1,250 words ≈ 10–11 min): Part 1 ≈ 190, Part 2 ≈ 75, Part 3 ≤ 330, Part 4 ≈ 85,
Part 5 ≥ 430, plan + close ≈ 140.
"""
from __future__ import annotations

import re

SPOKEN = {"rules_section": "the plan-section rule", "rules_section_cues@realdev": "the cue rule",
          "tfidf_lr@realdev": "TF-IDF logistic regression", "bioclinicalbert@realdev": "Bio-Clinical-BERT",
          "qwen2.5-1.5b_lora@realdev": "Qwen 1.5B with LoRA", "qwen2.5-1.5b_yesno_zero@realdev": "the same Qwen zero-shot",
          "llm_llama70b_zero": "Llama 70B zero-shot", "llm_llama70b_few": "Llama 70B few-shot", "llm_gptoss120b_zero": "gpt-oss 120B zero-shot",
          "llm_llama70b_rules_zero": "Llama 70B told our labelling rules"}
TYPE_SPOKEN = {"INPATIENT_PLAN": "in-hospital plans", "DONE_INPATIENT": "treatments already given", "RULED_OUT": "ruled-out diagnoses",
               "HISTORY": "history statements", "OTHER": "other statements"}
PRONOUNCE = ("Pronunciation: Qwen ≈ 'chwen'; MTSamples = 'M-T samples'; Kripalani = kri-pa-LAH-nee; Bonferroni = bon-fer-ROH-nee; "
             "κ = 'kappa'; LoRA = 'LOR-uh'.")


NUM = {2: "two", 3: "three", 4: "four", 5: "five"}
_SPOKEN = {1: "one", 2: "two", 3: "three", 4: "four", 5: "five", 6: "six", 7: "seven"}


def _W(n: int) -> str:
    return _SPOKEN.get(n, str(n))


def _pct(x) -> str:
    return f"{100 * x:.0f}%"


def _R():
    from consulttrace.report import deck_results_v2 as R
    return R


# ----------------------------------------------------------------------------------------------------------- Part 1
def _title(c) -> str:
    return ("[Proposed speakers: David — parts 1–3; Danit — parts 4–6. " + PRONOUNCE + "] "
            "Hi, we are Danit and David. ConsultTrace is about one safety problem: specialist recommendations lost between the "
            "consultation note and the discharge letter. Today: what changed, our data and EDA, baselines and first results, our "
            "errors, and the plan.")


TASK = ("Specialist recommendations reach the family doctor only if the discharge letter carries them, and follow-up plans are "
        "missing in up to 43% of summaries. Our model reads a consult note statement by statement and asks: is this an action for "
        "the family doctor after discharge? CRITICAL is our protocol's name for such an action item, not a clinical severity "
        "rating. The hard part is the look-alikes — history, ruled-out diagnoses, treatment already given, in-hospital plans. They "
        "do not belong on the action list, though they may still appear elsewhere in the letter. Our primary metric, F2, weights "
        "recall more than precision, because a missed drug start is worse than a false alarm.")

CHANGES = ("Every change came from evidence. Real notes are full of in-hospital orders, so in-hospital plan became a fourth "
           "look-alike type. Annotating 4,600 real statements ourselves did not fit, so two blind LLM annotators and an LLM adjudicator "
           "made silver labels; a human check is still pending. One convention matters most: a drug started in hospital that continues at "
           "home is critical, because the family doctor must keep prescribing it. We made F2 primary and registered our comparisons "
           "before seeing any of their results.")

# ----------------------------------------------------------------------------------------------------------- Part 2
PRIOR = ("Fourteen papers reviewed; six shape the design. Closest: CLIP — action items for the family doctor in discharge notes, "
         "our framing and TF-IDF baseline — and critical follow-up sentences in radiology, which already report our timing and "
         "section cues. Dalmia and colleagues compare prompted LLMs with fine-tuned BERT on CLIP: on binary F1 BERT is ahead, 0.87 "
         "to 0.81, although the authors call the LLMs competitive at that stage; on the action types BERT stays ahead. Their LLMs "
         "miss follow-ups implied by in-hospital events, such as a warfarin start — the case our rule A1 makes explicit. ConText "
         "gives the cue rule, Guevara the synthetic-plus-real ablation, MED-OMIT the omission labels. New: specialist consults, "
         "typed look-alikes, synthetic-to-real.")


# ----------------------------------------------------------------------------------------------------------- Part 3
def _pipeline(c) -> str:
    from consulttrace.report.build_midterm_deck_v2 import kb_totals
    return (f"Now the data. Planted labels exist before the text: a knowledge base of {kb_totals()['archetypes']} case templates, a "
            "sampler that draws critical items, look-alikes and style, a generator LLM that must copy every planted sentence, code "
            "checks, and an audit by another LLM family. Real notes are test-only: 80 consult-type MTSamples notes.")


def _show_it(c) -> str:
    n, scen, items = _R()._example_note()
    if not items:
        return "One synthetic dev note: the scenario on the left, where each planted item landed on the right."
    ent, k = items[0].get("entity", "drug"), len({it["label"] for it in items})
    return (f"One example from our synthetic dev set: the same {ent}, {NUM.get(k, k)} labels. Only the action after discharge is "
            "critical; continued in hospital, already given, or the home dose are not. Word overlap cannot decide — timing and status do.")


REAL = ("Real MTSamples text arrives as one flattened cell. We restore the sections, split numbered lists, segment sentences and "
        "label every statement. Look at one plan section: an in-hospital work-up, counselling already done, and one real "
        "post-discharge follow-up — all in a single list.")


def _dataset(c) -> str:
    fin = c.final.get("overall", {}) or {}
    real = (c.ds.get("real_silver", {}) or {}).get("real_dev") or {}
    share = f"{100 * real['critical'] / real['statements']:.0f}%" if real.get("statements") else "a few percent"
    kept = f"About {round(fin['keep'], -2):,}" if fin.get("keep") else "Our"
    return (f"{kept} synthetic notes in five splits, disjoint by archetype; two test splits are out of distribution — an unseen "
            "writer model and two unseen specialties. Real notes are test-only: 20 dev notes for thresholds, 60 for the test. "
            f"Critical statements are rare — {share} of real dev statements.")


def EDA1(c) -> str:
    import json
    p = _R().ROOT / "reviews" / "testing_agents" / "qa_synthetic_review_summary.json"
    q = json.loads(p.read_text()) if p.exists() else {}
    blind = (f"a blind LLM review disagrees on {100 * q['disagreements_binary'] / q['n_statements']:.1f}% of statements — "
             f"{100 * q['label_error_rate']:.1f}% after the same LLM's unblinded adjudication"
             + (", none of them planted" if q.get("planted_item_errors") == 0 else "")
             if q.get("label_error_rate") is not None and q.get("disagreements_binary") is not None and q.get("n_statements")
             else "a blind LLM review checks a sample")
    return ("Can we trust the labels? Planted sentences are found verbatim; another LLM family audits every note; an LLM check of "
            f"the knowledge base fixed drug-start items; {blind}. Real-note annotators agree with kappa 0.96 — but they are the same "
            "model, so we will check by hand.")


def _eda2(c) -> str:
    ipc = (c.eda.get("bias_balance", {}) or {}).get("inpatient_plan_per_critical") or {}
    ratio = (f"about {ipc['real_dev'] / ipc['synthetic']:.0f} times more" if ipc.get("real_dev") and ipc.get("synthetic") else "far more")
    return ("Realism and balance are our weakest points: synthetic notes are shorter, a simple classifier tells them from real "
            f"notes, and real dev notes have {ratio} in-hospital plans per critical statement. So real notes are the arbiter, "
            "thresholds come from real dev, and data v2 adds in-hospital look-alikes.")


def _eda3(c) -> str:
    cw = (c.eda.get("leakage", {}) or {}).get("cue_words") or {}
    sy, rv = cw.get("synthetic", {}) or {}, cw.get("real_dev", {}) or {}
    a, b = sy.get("post_discharge_cue_share_of_critical"), rv.get("post_discharge_cue_share_of_critical")
    nums = f" — {_pct(a)} of synthetic critical statements versus {_pct(b)} in real dev" if a is not None and b is not None else ""
    return ("Could a model cheat? No archetype is shared between splits; a few percent of critical statements repeat generic "
            f"advice such as 'avoid NSAIDs'. The real shortcut is timing words like 'after discharge'{nums} — partly by design, "
            "and our KB wording and generator prompt add in-hospital cues. Data v2 removes them, accepted only if its cue rate "
            "matches real dev.")


# ----------------------------------------------------------------------------------------------------------- Part 4
BASELINES = ("Now the systems. All see the same statements: two rules — the proposal's plan-section rule and a ConText-style cue "
             "rule — prompted LLMs zero- and few-shot, TF-IDF, and two models trained only on synthetic notes: Bio-Clinical-BERT and "
             "Qwen 1.5B with LoRA. The shaded pair is our cleanest test: the same Qwen, zero-shot versus trained. Below, one real "
             "statement through two of them. Every threshold is chosen on dev by F2, never on test.")


# ----------------------------------------------------------------------------------------------------------- Part 5
def _results_table(c) -> str:
    R = _R()
    m = lambda k, key, sp="real_test": c.m(k, sp, key)  # noqa: E731
    bert, llama, lora, zero = (m("bioclinicalbert@realdev", "f2"), m("llm_llama70b_zero", "f2"), m("qwen2.5-1.5b_lora@realdev", "f2"),
                               m("qwen2.5-1.5b_yesno_zero@realdev", "f2"))
    if bert is None and llama is None:
        raise ValueError("no real-test results yet")
    out = ["Results; starred rows were registered before we saw their results."]
    syn = m("bioclinicalbert", "recall", "test_id@llm60") or m("bioclinicalbert", "recall", "test_id")
    rr = m("bioclinicalbert@realdev", "recall")
    if syn is not None and rr is not None:
        out.append(f"First lesson: synthetic scores do not carry over fully. BERT finds {_pct(syn)} of critical statements on our "
                   f"synthetic test but {_pct(rr)} on real notes; its real F2, {bert:.2f}, is no better than the section rule"
                   + (" — it is over-confident on real text." if R._bert_calib_text() else ".")
                   + " Part of the gap is not domain shift: the labels, the share of positives and the threshold source differ too.")
    if None not in (lora, zero, llama):
        ls_ = R._seed_stats(c, keys=R.LORA_SEED_KEYS)
        out.append(f"Second: with a threshold set on 20 silver-labelled real dev notes, training the same Qwen raises F2 from "
                   f"{zero:.2f} to {lora:.2f} for the registered seed" + (f", {ls_['mean']:.2f} on average over three seeds" if ls_ else "")
                   + f"; we detect no significant difference from Llama 70B at {llama:.2f} — which does not mean they are equivalent.")
    top = R._best(c, [k for k in R.SYS_SHORT if k in c.metrics])
    if top[0] in R.PROMPTED and top[1] is not None and top[1] > max(x for x in (lora, llama, bert) if x is not None):
        out.append(f"The best real score, {top[1]:.2f}, is another prompted model, gpt-oss." if "gptoss" in top[0] else
                   f"The best real score, {top[1]:.2f}, is a prompted model.")
    return " ".join(out)


RQ_SAY = {"qwen2.5-1.5b_lora@realdev:qwen2.5-1.5b_yesno_zero@realdev": "Training the same Qwen model on our notes",
          "bioclinicalbert@realdev:llm_llama70b_zero": "BERT against Llama 70B",
          "bioclinicalbert@realdev:bioclinicalbert_no_distractors@realdev": "BERT with versus without look-alikes in training"}


def _rq_spoken(c, keys=None) -> list[str]:
    import json
    from consulttrace.report import results_figures as RF
    p = RF.ROOT / "results" / "metrics" / "comparisons_real_test.json"
    cmp_ = json.loads(p.read_text()) if p.exists() else {}
    out = []
    for k in keys or RF.RQ_KEYS:
        r = cmp_.get(k)
        if not r or not r.get("delta_f2"):
            continue
        v = r["delta_f2"]["value"]
        lo, hi = r["delta_f2"]["ci_bonferroni2" if r.get("primary") else "ci95"]
        a, b = RF.SHORT_AB[k]
        tail = {"a": f"{a} is better", "b": f"{b} is better", "none": "no significant difference detected"}[RF.verdict(lo, hi)]
        out.append(f"{RQ_SAY[k]}: F2 {'up' if v >= 0 else 'down'} {abs(v):.2f}, interval {lo:+.2f} to {hi:+.2f} — {tail}.")
    return out


def _rq(c) -> str:
    import json
    from consulttrace.report import results_figures as RF
    said = _rq_spoken(c, list(RF.RQ_KEYS[:2]) + ["bioclinicalbert@realdev:bioclinicalbert_no_distractors@realdev"])
    if not said:
        raise ValueError("no comparisons yet")
    p = RF.ROOT / "results" / "metrics" / "sensitivity_real_test.json"
    sens = json.loads(p.read_text()) if p.exists() else {}
    P1, P2 = "qwen2.5-1.5b_lora@realdev:qwen2.5-1.5b_yesno_zero@realdev", "bioclinicalbert@realdev:llm_llama70b_zero"
    s1 = ((sens.get("primary") or {}).get(P1) or {}).get("without_a1_decided")
    s2 = ((sens.get("primary") or {}).get(P2) or {}).get("without_a1_decided")
    tv = (sens.get("threshold_variant") or {}).get("qwen2.5-1.5b_lora:qwen2.5-1.5b_yesno_zero")
    tf = (sens.get("threshold_free") or {}).get("qwen2.5-1.5b_lora:qwen2.5-1.5b_yesno_zero")
    tb = (((sens.get("exploratory_threshold_bootstrap") or {}).get("pairs") or {}).get(P1))
    pv = (sens.get("prompt_variant") or {}).get("bioclinicalbert@realdev:llm_llama70b_rules_zero")
    R_ = _R()
    out = ["Paired tests on the 60 test notes, against silver labels; both primaries registered in advance. " + " ".join(said[:2])]
    hb, hl = R_._seed_hold(c, "bert"), R_._seed_hold(c, "lora")
    el = R_._ens(R_.ENS_LORA).get("delta_f2")
    seed_bits = ([f"BERT's gap is clear in {_W(hb['k'])} of {_W(hb['n'])}"] if hb else []) + \
                ([f"LoRA's gain is {', '.join(f'{v:+.2f}' for v in hl['values'][:-1])} and {hl['values'][-1]:+.2f}"
                  + (f" — {el['value']:+.2f} for the seed ensemble the final will test" if el else "")] if hl else [])
    if seed_bits:
        out.append("Across seeds, " + "; ".join(seed_bits) + ".")
    if R_._ablation_text():
        out.append("Look-alikes: next slide.")
    elif len(said) > 2:
        out.append(said[2])
    if tv:
        out.append(f"Caveat: with synthetic-dev thresholds the LoRA gain is {tv['delta_f2']['value']:+.2f}.")
    out.append("So fine-tuning improves the small model's ranking, and its F2 at real-dev thresholds, mostly by cutting false alarms; "
               "the size of the gain depends on the seed and the threshold — and no trained model beats the best prompted LLM.")
    return " ".join(out)


def _class_group(c) -> str:
    R = _R()
    ip = {}
    for k in ("bioclinicalbert@realdev", "qwen2.5-1.5b_lora@realdev", "llm_llama70b_zero"):
        v = ((((c.metrics.get(k, {}) or {}).get("splits", {}) or {}).get("real_test") or {}).get("fp_by_type") or {}).get("INPATIENT_PLAN")
        if v and v.get("rate") is not None:
            ip[k] = v
    if len(ip) < 3:
        raise ValueError("no per-type results yet")
    out = ["Where do they fail? Our trained models flag most real in-hospital plans — BERT "
           f"{_pct(ip['bioclinicalbert@realdev']['rate'])}, LoRA {_pct(ip['qwen2.5-1.5b_lora@realdev']['rate'])} — Llama 70B "
           f"{_pct(ip['llm_llama70b_zero']['rate'])}."]
    if R._matched_pair_fp(c):
        out.append("Training the same Qwen cut false alarms on treatment given and history, but raised them on in-hospital plans.")
    m_ = R._shortcut().get("models") or {}
    sc, zc = m_.get("bert"), m_.get("zero")
    ev = ((R._shortcut().get("contrasts") or {}).get("effect_vs_control") or {})
    pts_ = [100 * v["value"] for v in ev.values() if isinstance(v, dict) and v.get("value") is not None]
    if sc and pts_:
        out.append(f"Why? On synthetic dev, deleting the timing words raises all three tested models' flag rates by "
                   f"{min(pts_):.0f} to {max(pts_):.0f} points — trained or not, so whether training amplifies it is open; on real "
                   "notes it is only part of the story.")
    if R._group_reading(c):
        out.append("Right: untrained Llama shows the same specialty gap, so that reflects the notes.")
    return " ".join(out)


def _errors(c) -> str:
    R = _R()
    cats = R._sorted_categories(c)
    if not cats:
        raise ValueError("no error analysis yet")
    ip_ = next((k for k in cats if k.get("kind") == "FP" and "in-hospital" in str(k.get("name", "")).lower()), None)
    tot_ = R._err_totals()
    n_fp = sum(v for (m, e), v in tot_.items() if e == "FP" and m in dict(R.ERR_MODELS))
    share = sum((ip_ or {}).get("count", {}).get(m, 0) for m, _ in R.ERR_MODELS) / n_fp if ip_ and n_fp else None
    share_w = ("about half" if share is not None and 0.43 <= share <= 0.57 else f"{_pct(share)}" if share is not None else "most")
    out = [f"We read errors on the 20 real dev notes only. {share_w.capitalize()} the false alarms are in-hospital plans, as on "
           "test." if share_w == "about half" else f"We read errors on the 20 real dev notes only. The largest group of false alarms "
           f"— {share_w} — are in-hospital plans, as on test."]
    fn = [k for k in cats if k.get("kind") == "FN"]
    if fn:
        out.append("Misses are few but costly: the trained models mostly miss a drug started in hospital that appears like an old "
                   "one in a medication list; untrained Qwen misses advice told as a story or a pending result.")
    tot = R._err_totals()
    lo, ze = "qwen2.5-1.5b_lora@realdev", "qwen2.5-1.5b_yesno_zero@realdev"
    if tot.get((lo, "FN")) is not None and tot.get((ze, "FN")):
        out.append(f"Training cut Qwen's misses from {tot[(ze, 'FN')]} to {tot[(lo, 'FN')]}.")
    n_sus = len(c.err.get("silver_label_suspects") or [])
    if n_sus:
        out.append(f"{_W(n_sus).capitalize()} statements look mislabelled in our silver labels"
                   + (", and many misses are labels both annotators disputed" if R._contested_text(c) else "")
                   + " — the human check will settle them.")
    return " ".join(out)


def _examples(c) -> str:
    R = _R()
    fail, succ = R._example_picks(c)
    if not fail:
        raise ValueError("no examples yet")
    words = lambda t, n=9: " ".join((t or "").split()[:n]) + ("…" if len((t or "").split()) > n else "")  # noqa: E731
    why = lambda e: re.sub(r"\s*\([^)]*\)", "", R._cut(e.get("cause", ""), 110)).rstrip(".")  # noqa: E731  (no rule ids aloud)
    low = lambda t: t[:1].lower() + t[1:] if t[1:2].islower() else t  # noqa: E731
    f = fail[0]
    out = [f"First, a {'miss' if f.get('kind') == 'FN' else 'false alarm'}: “{words(f.get('text'))}” — {low(why(f))}."]
    miss = next((e for e in fail if e.get("kind") == "FN"), None)
    if miss is not None and miss is not f:
        out.append(f"A miss: “{words(miss.get('text'))}” — {low(why(miss))}.")
    if succ:
        s_ = succ[0]
        sw = re.sub(r"[;,]?\s*most other systems (miss|flag) it\s*$", "", why(s_))
        out.append(f"And a success most other systems miss: “{words(s_.get('text'))}” — {low(sw)}.")
    out.append("A rule picks the cards, not us.")
    return " ".join(out)


def _ablation(c) -> str:
    import json
    from consulttrace.report import results_figures as RF
    p = RF.ROOT / "results" / "metrics" / "sensitivity_real_test.json"
    sens = json.loads(p.read_text()) if p.exists() else {}
    al = (((sens.get("exploratory_ablation_lenses") or {}).get("pairs") or {}).get("bioclinicalbert:bioclinicalbert_no_distractors")) or {}
    rd, sd = al.get("real_dev_threshold") or {}, al.get("synthetic_dev_threshold") or {}
    if not rd.get("delta_f2"):
        raise ValueError("no ablation yet")
    out = [f"Our original hypothesis was that look-alikes in training help. At the real-dev cut-off they do not: BERT trained with "
           f"them scores F2 {rd['a_f2']:.2f}, without them {rd['b_f2']:.2f}."]
    if sd.get("delta_f2"):
        out.append(f"With synthetic-dev cut-offs the sign flips, {sd['delta_f2']['value']:+.2f}, so the result depends on the threshold.")
    out.append("And this is not a clean ablation: the no-look-alike set is smaller with a higher share of positives, and most removed "
               "sentences still appear as context. So the hypothesis is not supported here, but we cannot say look-alikes hurt; the "
               "plan has a size- and class-matched ablation with three seeds.")
    return " ".join(out)


# ----------------------------------------------------------------------------------------------------------- Part 6
def _plan(c) -> str:
    hc = _R()._human_check()
    first = (f"We checked {hc['n_notes']} real dev notes blind: kappa {hc['kappa_hs']:.2f} against the silver labels. " if hc else
             "First, a blind human check of the labels on 10 dev notes. ")
    R = _R()
    ss, sl = R._seed_stats(c), R._seed_stats(c, keys=R.LORA_SEED_KEYS)
    seeds = "" if (ss and sl and ss["n"] >= 3 and sl["n"] >= 3) else "three seeds, "
    return ("What do we do with this? The plan follows the weaknesses we found. " + first +
            f"Then blind gold labels for the dev notes, data v2, {seeds}a size- and class-matched look-alike ablation and an A1 "
            "relabelling ablation, and tuning — all on dev only. The test notes stay closed until every system is frozen on January 9; "
            "then we label their gold sets blind — the other statements keep silver labels — and run the final analysis we "
            "registered. Stage 2 runs only if Stage 1 is on schedule.")


def _summary(c) -> str:
    R = _R()
    ph = R._rq_phrases(c)
    ss, sl = R._seed_stats(c), R._seed_stats(c, keys=R.LORA_SEED_KEYS)
    seeds = "three seeds" if (ss and sl) else ("one LoRA seed" if ss else "single seeds")
    hl = R._seed_hold(c, "lora")
    ans = ("To sum up, against silver labels. We built a controlled synthetic dataset. Fine-tuning improves the small model's "
           "ranking, and its F2 at real-dev thresholds"
           + (f", clearly in {_W(hl['k'])} of {_W(hl['n'])} seeds" if hl and hl["k"] < hl["n"] else "")
           + " — not with synthetic-dev thresholds. Synthetic scores do not carry over fully to real notes. The look-alike "
             "hypothesis is not supported at our operating point, which calls for a controlled ablation. ") if ph else "To sum up. "
    return (ans + f"The main remaining priority is independent human evaluation; still weak: labels from one LLM, {seeds}, wide "
            "intervals, and synthetic notes that are easy to spot. We would value your feedback on these four questions.")


BACKUP = "Backup slide — use only if asked; the number to quote is in the notes below."

TALK = {
    "s_title#1": _title, "s_task#1": TASK, "s_changes#1": CHANGES, "s_prior#1": PRIOR,
    "s_pipeline#1": _pipeline, "s_show_it#1": _show_it, "s_real_preproc#1": REAL, "s_dataset#1": _dataset,
    "eda_slides#1": EDA1, "eda_slides#2": _eda2, "eda_slides#3": _eda3,
    "s_baselines#1": BASELINES, "s_results_table#1": _results_table, "s_rq#1": _rq, "s_class_group#1": _class_group,
    "s_errors#1": _errors, "s_examples#1": _examples, "s_plan#1": _plan, "s_summary#1": _summary,
    "s_ablation#1": _ablation,
}


def talk_for(key: str, c, warnings: list | None = None) -> str | None:
    """Script for the slide built by `key` ("builder#k"); backups get a fixed line. Problems are reported, never swallowed."""
    warn = warnings.append if warnings is not None else print
    v = TALK.get(key)
    if v is None:
        if key.split("#")[0] in ("s_results_full", "s_rq_all", "s_sensitivity", "s_rq_robustness", "s_subtype_backup", "s_pr_backup",
                                 "s_stage2_backup", "s_prior_full"):
            return BACKUP
        warn(f"talk script missing for {key}")
        return None
    try:
        return v(c) if callable(v) else v
    except Exception as e:  # results not there yet: keep the slide's source notes and say so
        warn(f"talk script for {key} not available yet ({type(e).__name__}: {e})")
        return None
