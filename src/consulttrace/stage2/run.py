"""Stage 2 (exploratory) runner: omission detection on the synthetic discharge-letters pilot.

    PYTHONPATH=src .venv/bin/python -m consulttrace.stage2.run                 # detector (a) + evaluation of every cached LLM answer
    PYTHONPATH=src .venv/bin/python -m consulttrace.stage2.run --llm smoke     # + LLM judge on <= 5 letters (separate cache)
    PYTHONPATH=src .venv/bin/python -u -m consulttrace.stage2.run --llm full   # + the full, resumable LLM judge run (GPU)

Outputs (results/stage2/): stage2_results.json, stage2_summary.md, unit_decisions.jsonl, figures/*.png and the LLM
answer caches llm_cache/*.jsonl. Synthetic data only: no real-note file is opened.
"""
from __future__ import annotations

import argparse
import collections
import hashlib
import json
import os
import platform
import random
import subprocess
import sys
import time
from pathlib import Path

os.environ.setdefault("HF_HUB_OFFLINE", "1")  # every model comes from the local Hugging Face cache
os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")
os.environ.setdefault("TRANSFORMERS_VERBOSITY", "error")  # the known tokenizer-regex warning is checked and documented

import yaml  # noqa: E402

from consulttrace.stage2 import data as D  # noqa: E402
from consulttrace.stage2 import llm_judge as J  # noqa: E402
from consulttrace.stage2 import matcher as Mt  # noqa: E402
from consulttrace.stage2 import metrics as M  # noqa: E402

ROOT = D.ROOT
OUT = ROOT / "results" / "stage2"
SUBSETS_ORACLE = ("all", "test", "dev_train", "dev", "train", "test_id", "test_ood_generator", "test_ood_specialty")
SUBSETS_E2E = ("all", "test", "dev_train", "dev", "test_id", "test_ood_generator", "test_ood_specialty")
FULL_RUN_COMMAND = ("cd ~/ConsultTrace_final && PYTHONPATH=src PYTHONDONTWRITEBYTECODE=1 "
                    "PATH=/opt/homebrew/bin:$PATH .venv/bin/python -u -m consulttrace.stage2.run --llm full "
                    "2>&1 | tee -a results/stage2/llm_cache/judge_full_run.log")


def load_config(path: str | Path) -> dict:
    return yaml.safe_load(Path(path).read_text())


def _rel(p: Path) -> str:
    p = Path(p).resolve()
    return str(p.relative_to(ROOT)) if p.is_relative_to(ROOT) else p.name


def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for block in iter(lambda: fh.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def input_hashes(cfg: dict, systems: list[str]) -> dict:
    """SHA-256 of every input file (synthetic only), so a later rebuild of the inputs is detectable."""
    paths = [ROOT / cfg["dataset"]["letters"], ROOT / cfg["dataset"]["statements"]]
    paths += [ROOT / "results" / "predictions" / s / f"{sp}.jsonl" for s in systems
              for sp in cfg["end_to_end"]["prediction_splits"]]
    return {_rel(p): _sha256(p) for p in paths}


def _git_commit() -> str | None:
    try:
        return subprocess.run(["git", "rev-parse", "HEAD"], cwd=ROOT, capture_output=True, text=True, check=True).stdout.strip()
    except Exception:
        return None


def build_context(cfg: dict) -> dict:
    rows = D.read_jsonl(ROOT / cfg["dataset"]["letters"])
    letters, counts = D.filter_letters(rows)
    statements = D.load_note_statements(ROOT / cfg["dataset"]["statements"], {r["note_id"] for r in rows})
    e2e = cfg["end_to_end"]
    systems = list(e2e["primary"]) + list(e2e.get("seed_sensitivity", []))
    preds = {s: D.load_predictions(s, tuple(e2e["prediction_splits"])) for s in systems}
    return {"rows": rows, "letters": letters, "L": {lt.letter_id: lt for lt in letters}, "counts": counts,
            "all_letters": [D.letter_from_row(r) for r in rows], "failing": {r["letter_id"] for r in rows if not D.is_valid(r)},
            "statements": statements, "preds": preds, "settings": D.build_settings(letters, statements, preds),
            "systems": systems, "primary": list(e2e["primary"])}


def setting_counts(ctx: dict) -> dict:
    out = {}
    for setting, by_letter in ctx["settings"].items():
        units = [u for us in by_letter.values() for u in us]
        omitted = covered = 0
        for lid, us in by_letter.items():
            om = ctx["L"][lid].omitted
            omitted += len(om)
            covered += len(om & {i for u in us for i in u.items})
        out[setting] = {"letters": len(by_letter), "units": len(units),
                        "units_with_gold_item": sum(bool(u.items) for u in units),
                        "units_stage1_false_positive": sum(not u.items for u in units),
                        "letters_without_units": sum(not us for us in by_letter.values()),
                        "omitted_pairs": omitted, "omitted_pairs_predicted_critical": covered,
                        "splits": dict(sorted(collections.Counter(ctx["L"][lid].split for lid in by_letter).items()))}
    return out


def stage1_fp_types(ctx: dict, setting: str) -> dict:
    """Gold types of the Stage-1 false-positive statements that became recommendation units."""
    st = {s["statement_id"]: s for ss in ctx["statements"].values() for s in ss}
    c = collections.Counter(st[u.statement_ids[0]]["type"] for us in ctx["settings"][setting].values() for u in us if not u.items)
    return dict(c.most_common())


def summarize_subsets(rows: list[dict], subsets, n_boot: int, seed: int) -> dict:
    return {sub: M.summarize([r for r in rows if D.in_subset(r["split"], sub)], n_boot, seed) for sub in subsets}


def _test(rows: list[dict]) -> list[dict]:
    return [r for r in rows if D.in_subset(r["split"], "test")]


def matcher_rows(L: dict, settings: dict, scores: dict, threshold: float, matcher: str, setting: str) -> list[dict]:
    return [M.score_letter(L[lid], units, [r[matcher] < threshold for r in scores[setting][lid]])
            for lid, units in sorted(settings[setting].items())]


def oracle_scored_units(L: dict, oracle: dict, oracle_scores: dict, keep) -> list[tuple[dict, int]]:
    """(similarity row, 1 if OMITTED) for every oracle unit of the letters for which keep(letter) is true."""
    out = []
    for lid, units in sorted(oracle.items()):
        lt = L[lid]
        if keep(lt):
            out += [(r, int(lt.status[u.items[0]] == "OMITTED")) for u, r in zip(units, oracle_scores[lid])]
    return out


def choose_thresholds(L: dict, oracle: dict, oracle_scores: dict, splits: set[str]) -> dict:
    """Per matcher: max-F2 threshold on the oracle units of letters from `splits` only (dev)."""
    units = oracle_scored_units(L, oracle, oracle_scores, lambda lt: lt.split in splits)
    out = {}
    for m in Mt.MATCHERS:
        out[m] = Mt.select_threshold([r[m] for r, _ in units], [y for _, y in units])
        out[m]["chosen_on_splits"] = sorted(splits)
    return out


def run_detector_a(ctx: dict, cfg: dict, embed, n_boot: int, seed: int, log=print) -> dict:
    min_tok = int(cfg["matcher"]["min_sentence_tokens"])
    t0 = time.time()
    scores, sentences = Mt.score_settings(ctx["L"], ctx["settings"], embed, min_tok)
    log(f"detector (a): similarities computed in {time.time() - t0:.0f}s")
    thr_splits = set(cfg["splits"]["threshold"])
    thresholds = choose_thresholds(ctx["L"], ctx["settings"]["oracle"], scores["oracle"], thr_splits)
    ranking = {}
    for m in Mt.MATCHERS:
        ranking[m] = {}
        for sub in ("test", "dev", "train", "all"):
            us = oracle_scored_units(ctx["L"], ctx["settings"]["oracle"], scores["oracle"],
                                     lambda lt, sub=sub: D.in_subset(lt.split, sub))
            ranking[m][sub] = Mt.ranking_metrics([r[m] for r, _ in us], [y for _, y in us])
    rows, metrics = {}, {}
    for m in Mt.MATCHERS:
        rows[m], metrics[m] = {}, {}
        for setting in ctx["settings"]:
            rows[m][setting] = matcher_rows(ctx["L"], ctx["settings"], scores, thresholds[m]["threshold"], m, setting)
            if setting == "oracle":
                subs = SUBSETS_ORACLE
            elif setting.removeprefix("e2e:") in ctx["primary"]:
                subs = SUBSETS_E2E
            else:
                subs = ("test", "dev")
            metrics[m][setting] = summarize_subsets(rows[m][setting], subs, n_boot, seed)
    paired = []
    for m in Mt.MATCHERS:
        for s in ctx["primary"]:
            for stat in ("recall", "fa_per_letter"):
                d = M.paired_delta(_test(rows[m][f"e2e:{s}"]), _test(rows[m]["oracle"]), stat, n_boot, seed)
                paired.append({"a": f"{m}, end-to-end {s}", "b": f"{m}, oracle", "subset": "test", **d})
    for stat in ("recall", "fa_per_letter", "f2"):
        d = M.paired_delta(_test(rows["lexical"]["oracle"]), _test(rows["embedding"]["oracle"]), stat, n_boot, seed)
        paired.append({"a": "lexical, oracle", "b": "embedding, oracle", "subset": "test", **d})
    # sensitivity: every written letter, check failures included (their construction labels may be wrong)
    L_all = {lt.letter_id: lt for lt in ctx["all_letters"]}
    unfiltered = {"oracle": {lid: D.gold_units(lt, ctx["statements"][lt.note_id]) for lid, lt in L_all.items()}}
    sc_all, _ = Mt.score_settings(L_all, unfiltered, embed, min_tok)
    sens = {}
    for m in Mt.MATCHERS:
        rs = _test(matcher_rows(L_all, unfiltered, sc_all, thresholds[m]["threshold"], m, "oracle"))
        sens[m] = {"all_letters_test": M.summarize(rs, n_boot, seed),
                   "failing_letters_only_test": M.summarize([r for r in rs if r["letter_id"] in ctx["failing"]], n_boot, seed)}
    writers = sorted({lt.writer for lt in ctx["letters"]})
    by_writer = {m: {w: M.summarize([r for r in _test(rows[m]["oracle"]) if ctx["L"][r["letter_id"]].writer == w], n_boot, seed)
                     for w in writers} for m in Mt.MATCHERS}
    # post hoc sensitivity (motivated by a test-split false alarm in the error analysis): the minimum length of a letter
    # sentence; thresholds re-chosen on dev for every value, oracle recommendations
    min_tok_sens = {}
    for mt in cfg["matcher"].get("min_sentence_tokens_sensitivity", []):
        oracle_only = {"oracle": ctx["settings"]["oracle"]}
        sc = scores if mt == min_tok else Mt.score_settings(ctx["L"], oracle_only, embed, int(mt))[0]
        ths = choose_thresholds(ctx["L"], oracle_only["oracle"], sc["oracle"], thr_splits)
        min_tok_sens[str(mt)] = {}
        for m in Mt.MATCHERS:
            rs = _test(matcher_rows(ctx["L"], oracle_only, sc, ths[m]["threshold"], m, "oracle"))
            min_tok_sens[str(mt)][m] = {"threshold": ths[m]["threshold"], "dev_f2": ths[m]["f2"],
                                        "test": M.summarize(rs, n_boot, seed)}
    return {"scores": scores, "sentences": sentences, "rows": rows, "thresholds": thresholds, "ranking_oracle": ranking,
            "metrics": metrics, "paired": paired, "sensitivity_unfiltered_letters": sens, "oracle_test_by_writer": by_writer,
            "sensitivity_min_sentence_tokens_post_hoc": min_tok_sens,
            "min_sentence_tokens": min_tok, "embedding_model": cfg["matcher"]["embedding_model"],
            "mean_letter_sentences": sum(len(v) for v in sentences.values()) / max(1, len(sentences))}


def smoke_letter_ids(ctx: dict, cfg: dict) -> set[str]:
    """Seeded sample of <= 5 letters from notes of the smoke splits (dev) that have Stage-1 predictions, so the
    end-to-end prompts are exercised too."""
    lcfg = cfg["llm_judge"]
    splits = set(lcfg.get("smoke_splits", ["dev"]))
    pool = sorted(lid for lid in ctx["settings"][f"e2e:{ctx['primary'][0]}"] if ctx["L"][lid].split in splits)
    k = min(int(lcfg.get("smoke_letters", 5)), 5, len(pool))
    return set(random.Random(int(lcfg.get("smoke_seed", 0))).sample(pool, k))


def llm_eval(ctx: dict, cfg: dict, cache_path: Path, letter_ids: set[str] | None, n_boot: int, seed: int,
             version: str = J.CURRENT) -> dict:
    """Score every cached answer. Metrics (with CIs) only for settings whose every letter is answered."""
    lcfg = cfg["llm_judge"]
    names = [s for s in lcfg["settings"] if s in ctx["settings"]]
    jobs, keymap = J.plan_jobs(ctx["L"], ctx["settings"], names, lcfg, letter_ids, version)
    cache = J.load_cache(cache_path)
    recs = [cache[j["key"]] for j in jobs if j["key"] in cache]
    out = {"cache": str(cache_path.relative_to(ROOT)), "prompt_version": version, "n_prompts_planned": len(jobs),
           "n_prompts_cached": len(recs), "settings": {}, "rows": {}, "flags": {}}
    if recs:
        out["n_responses_fully_parsed"] = sum(r["parsed_all"] for r in recs)
        out["generation_seconds_per_prompt"] = sum(r["batch_seconds"] / r["batch_size"] for r in recs) / len(recs)
        out["mean_output_tokens"] = sum(r["n_output_tokens"] for r in recs) / len(recs)
        out["mean_prompt_tokens"] = sum(r["n_prompt_tokens"] for r in recs) / len(recs)
    for setting in names:
        units = {lid: us for lid, us in ctx["settings"][setting].items() if letter_ids is None or lid in letter_ids}
        flags, unanswered, missing = J.decisions(cache, keymap, setting, units)
        rows = [M.score_letter(ctx["L"][lid], units[lid], flags[lid], unanswered[lid]) for lid in sorted(flags)]
        res = {"coverage": {"letters": len(units), "letters_answered": len(flags), "letters_missing": len(missing),
                            "complete": not missing and bool(units)}}
        if rows and letter_ids is not None:
            res["smoke_totals"] = M.summarize(rows, 0, seed)
        elif rows and not missing:
            res["metrics"] = summarize_subsets(rows, SUBSETS_ORACLE if setting == "oracle" else SUBSETS_E2E, n_boot, seed)
        elif rows:
            res["partial_totals_answered_letters_only"] = M.summarize(rows, 0, seed)
        out["settings"][setting] = res
        out["rows"][setting] = rows
        out["flags"][setting] = flags
    return out


def unit_label(lt: D.Letter, u: D.Unit) -> str:
    if not u.items:
        return "NOT_CRITICAL"
    return "OMITTED" if set(u.items) & lt.omitted else "PRESERVED"


def _pick(rng: random.Random, xs: list[dict], k: int) -> list[dict]:
    return sorted(rng.sample(xs, min(k, len(xs))), key=lambda e: e["id"])


def error_examples(ctx: dict, a: dict, matcher: str, n: int, seed: int, causes: dict) -> dict:
    """Seeded samples of the primary matcher's errors on the test-split notes (oracle) + end-to-end-only error sources."""
    thr = a["thresholds"][matcher]["threshold"]
    other = "embedding" if matcher == "lexical" else "lexical"
    st = {s["statement_id"]: s for ss in ctx["statements"].values() for s in ss}
    missed, false_alarms = [], []
    for lid, units in sorted(ctx["settings"]["oracle"].items()):
        lt = ctx["L"][lid]
        if not D.in_subset(lt.split, "test"):
            continue
        for u, r in zip(units, a["scores"]["oracle"][lid]):
            lab = unit_label(lt, u)
            flagged = r[matcher] < thr
            if not ((lab == "OMITTED" and not flagged) or (lab == "PRESERVED" and flagged)):
                continue
            best = a["sentences"][lid][r[f"{matcher}_best"]] if r[f"{matcher}_best"] is not None else ""
            ent = lt.entity.get(u.items[0], "")
            ex = {"id": f"{matcher}|oracle|{lid}|{u.unit_id}", "letter_id": lid, "split": lt.split, "writer": lt.writer,
                  "variant": lt.variant, "item_type": lt.item_type.get(u.items[0]), "entity": ent, "gold": lab,
                  "recommendation": u.text, "best_letter_sentence": best, "score": round(r[matcher], 3),
                  "other_matcher_score": round(r[other], 3), "threshold": round(thr, 3),
                  "entity_in_best_sentence": bool(ent) and ent.lower().split()[0] in best.lower()}
            (missed if lab == "OMITTED" else false_alarms).append(ex)
    rng = random.Random(seed)
    out = {"matcher": matcher, "threshold": thr, "n_missed_omissions_test": len(missed),
           "n_false_alarms_test": len(false_alarms),
           "missed_entity_in_best_sentence": sum(e["entity_in_best_sentence"] for e in missed),
           "false_alarm_entity_in_best_sentence": sum(e["entity_in_best_sentence"] for e in false_alarms),
           "missed_omissions": _pick(rng, missed, n), "false_alarms": _pick(rng, false_alarms, n), "end_to_end": {}}
    for s in ctx["primary"]:
        setting = f"e2e:{s}"
        lost, fa_s1 = [], []
        for lid, units in sorted(ctx["settings"][setting].items()):
            lt = ctx["L"][lid]
            if not D.in_subset(lt.split, "test"):
                continue
            cov = {i for u in units for i in u.items}
            for item in sorted(lt.omitted - cov):
                gu = next(u for u in ctx["settings"]["oracle"][lid] if u.items == [item])
                lost.append({"id": f"stage1|{setting}|{lid}|{item}", "letter_id": lid, "split": lt.split,
                             "recommendation": gu.text, "gold": "OMITTED", "cause_auto": "not predicted CRITICAL by Stage 1"})
            for u, r in zip(units, a["scores"][setting][lid]):
                if not u.items and r[matcher] < thr:
                    best = a["sentences"][lid][r[f"{matcher}_best"]] if r[f"{matcher}_best"] is not None else ""
                    fa_s1.append({"id": f"{matcher}|{setting}|{lid}|{u.unit_id}", "letter_id": lid, "split": lt.split,
                                  "recommendation": u.text, "gold": "NOT_CRITICAL", "gold_type": st[u.statement_ids[0]]["type"],
                                  "best_letter_sentence": best, "score": round(r[matcher], 3)})
        out["end_to_end"][setting] = {
            "n_omissions_lost_at_stage1": len(lost), "n_false_alarms_on_stage1_fp": len(fa_s1),
            "false_alarms_on_stage1_fp_by_type": dict(collections.Counter(x["gold_type"] for x in fa_s1).most_common()),
            "examples_lost_at_stage1": _pick(rng, lost, 2), "examples_false_alarm_stage1_fp": _pick(rng, fa_s1, 2)}
    groups = [out["missed_omissions"], out["false_alarms"]] + [v[k] for v in out["end_to_end"].values()
                                                                for k in ("examples_lost_at_stage1", "examples_false_alarm_stage1_fp")]
    for g in groups:
        for ex in g:
            ex["cause"] = causes.get(ex["id"])
    return out


def llm_error_examples(ctx: dict, flags: dict[str, list[bool]], n: int, seed: int, causes: dict) -> dict:
    missed, fas = [], []
    for lid, fl in sorted(flags.items()):
        lt = ctx["L"][lid]
        if not D.in_subset(lt.split, "test"):
            continue
        for u, f in zip(ctx["settings"]["oracle"][lid], fl):
            lab = unit_label(lt, u)
            ex = {"id": f"llm|oracle|{lid}|{u.unit_id}", "letter_id": lid, "writer": lt.writer, "variant": lt.variant,
                  "recommendation": u.text, "gold": lab}
            if lab == "OMITTED" and not f:
                missed.append(ex)
            elif lab == "PRESERVED" and f:
                fas.append(ex)
    rng = random.Random(seed)
    out = {"n_missed_omissions_test": len(missed), "n_false_alarms_test": len(fas),
           "missed_omissions": _pick(rng, missed, n), "false_alarms": _pick(rng, fas, n)}
    for g in (out["missed_omissions"], out["false_alarms"]):
        for ex in g:
            ex["cause"] = causes.get(ex["id"])
    return out


def write_unit_decisions(path: Path, ctx: dict, a: dict, llm_flags: dict) -> int:
    n = 0
    with open(path, "w", encoding="utf-8") as fh:
        for setting in ["oracle"] + [f"e2e:{s}" for s in ctx["primary"]]:
            for lid, units in sorted(ctx["settings"][setting].items()):
                lt = ctx["L"][lid]
                lf = llm_flags.get(setting, {}).get(lid)
                for i, (u, r) in enumerate(zip(units, a["scores"][setting][lid])):
                    rec = {"setting": setting, "letter_id": lid, "note_id": lt.note_id, "split": lt.split,
                           "variant": lt.variant, "writer": lt.writer, "unit_id": u.unit_id,
                           "statement_ids": u.statement_ids, "items": u.items, "gold": unit_label(lt, u),
                           "lexical": round(r["lexical"], 4), "embedding": round(r["embedding"], 4)}
                    for m in Mt.MATCHERS:
                        rec[f"{m}_flag"] = bool(r[m] < a["thresholds"][m]["threshold"])
                    rec["llm_flag"] = None if lf is None else bool(lf[i])
                    fh.write(json.dumps(rec, ensure_ascii=False) + "\n")
                    n += 1
    return n


def rerender(out: Path) -> dict:
    """Summary and figure from the saved results; causes re-read from error_causes.yaml."""
    from consulttrace.stage2 import report

    res = json.loads((out / "stage2_results.json").read_text())
    causes_path = out / "error_causes.yaml"
    causes = (yaml.safe_load(causes_path.read_text()) or {}) if causes_path.exists() else {}
    err = res["error_analysis"]
    groups = [err["missed_omissions"], err["false_alarms"]] + \
             [v[k] for v in err["end_to_end"].values() for k in ("examples_lost_at_stage1", "examples_false_alarm_stage1_fp")]
    if err.get("llm_judge"):
        groups += [err["llm_judge"]["missed_omissions"], err["llm_judge"]["false_alarms"]]
    for g in groups:
        for ex in g:
            ex["cause"] = causes.get(ex["id"])
    (out / "stage2_results.json").write_text(json.dumps(res, indent=1, ensure_ascii=False))
    fig = report.figure(res, out / "figures")
    (out / "stage2_summary.md").write_text(report.summary_md(res, fig))
    print(f"re-rendered {_rel(out)}/stage2_summary.md and figures/{fig.name}", flush=True)
    return res


def main(argv: list[str] | None = None) -> dict:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", default=str(ROOT / "configs" / "stage2.yaml"))
    ap.add_argument("--llm", choices=("off", "smoke", "full"), default="off",
                    help="run the LLM judge first: smoke (<= 5 letters, separate cache) or full (resumable). "
                         "Cached answers are evaluated in every mode.")
    ap.add_argument("--out", default=str(OUT))
    ap.add_argument("--n-boot", type=int, default=None)
    ap.add_argument("--report-only", action="store_true",
                    help="re-render stage2_summary.md and the figure from the saved stage2_results.json (and "
                         "error_causes.yaml) without recomputing anything")
    args = ap.parse_args(argv)
    if args.report_only:
        return rerender(Path(args.out))
    cfg = load_config(args.config)
    out = Path(args.out)
    (out / "figures").mkdir(parents=True, exist_ok=True)
    n_boot = args.n_boot if args.n_boot is not None else int(cfg["bootstrap"]["n"])
    seed = int(cfg["bootstrap"]["seed"])
    log = lambda s: print(s, flush=True)  # noqa: E731
    t0 = time.time()
    ctx = build_context(cfg)
    k = ctx["counts"]["kept"]
    log(f"dataset: {k['letters']} of {ctx['counts']['letters_written']} letters pass the check "
        f"({k['notes']} notes, {k['pairs']} pairs, {k['omitted_pairs']} OMITTED)")

    lcfg = cfg["llm_judge"]
    names = [s for s in lcfg["settings"] if s in ctx["settings"]]
    smoke_ids = smoke_letter_ids(ctx, cfg)
    run_stats = {}
    if args.llm == "smoke":
        jobs, _ = J.plan_jobs(ctx["L"], ctx["settings"], names, lcfg, smoke_ids)
        run_stats["smoke"] = J.run_jobs(jobs, lcfg, ROOT / lcfg["smoke_cache"], log)
    elif args.llm == "full":
        jobs, _ = J.plan_jobs(ctx["L"], ctx["settings"], names, lcfg, None)
        run_stats["full"] = J.run_jobs(jobs, lcfg, ROOT / lcfg["cache"], log)

    mcfg = cfg["matcher"]
    embed = Mt.SentenceEmbedder(mcfg["embedding_model"], mcfg.get("embedding_device", "cpu"), int(mcfg.get("embedding_threads", 4)))
    det_a = run_detector_a(ctx, cfg, embed, n_boot, seed, log)

    smoke = llm_eval(ctx, cfg, ROOT / lcfg["smoke_cache"], smoke_ids, 0, seed)
    v1_path = ROOT / lcfg["smoke_v1_cache"] if lcfg.get("smoke_v1_cache") else None
    smoke_v1 = None
    if v1_path is not None and v1_path.exists():
        v1_ids = {r["letter_id"] for r in J.load_cache(v1_path).values()}
        smoke_v1 = llm_eval(ctx, cfg, v1_path, v1_ids, 0, seed, version="omission_judge_v1")
        smoke_v1["letters"] = sorted(v1_ids)
        smoke_v1["letter_splits"] = {lid: ctx["L"][lid].split for lid in sorted(v1_ids)}
    full = llm_eval(ctx, cfg, ROOT / lcfg["cache"], None, n_boot, seed)
    full_complete = bool(full["settings"]) and all(v["coverage"]["complete"] for v in full["settings"].values())

    def smoke_block(s: dict, ids) -> dict:
        return {**{k2: v for k2, v in s.items() if k2 not in ("rows", "flags")}, "letters": sorted(ids),
                "pairs": [{"setting": st, **{f: r[f] for f in ("letter_id", "variant", "split", "n_units", "n_omitted",
                                                                 "caught", "missed", "fp", "n_unanswered")}}
                          for st, rows in s["rows"].items() for r in rows]}

    det_b = {"model_key": lcfg["model_key"], "repo": lcfg["repo"], "revision": lcfg.get("revision"),
             "decoding": J.decoding(lcfg), "batch_size": lcfg.get("batch_size"), "prompt_version": J.CURRENT,
             "prompt_sha256": J.prompt_sha256(), "system_prompt": J.PROMPTS[J.CURRENT][0],
             "user_template": J.PROMPTS[J.CURRENT][1], "settings": names,
             "prompt_history": {v: {"sha256": J.prompt_sha256(v), "status": "current" if v == J.CURRENT else
                                    "superseded after the 5-letter smoke test"} for v in J.PROMPTS},
             "tokenizer_note": "transformers warns that this tokenizer's pre-tokenizer regex is incorrect; with "
                               "fix_mistral_regex=True the token ids of all 516 planned prompts are identical, so the "
                               "stock tokenizer (LocalLLM) is used",
             "run_stats": run_stats, "full_run_command": FULL_RUN_COMMAND,
             "smoke": smoke_block(smoke, smoke_ids),
             "full": {**{k2: v for k2, v in full.items() if k2 not in ("rows", "flags")}, "complete": full_complete}}
    if smoke_v1 is not None:
        det_b["smoke_v1"] = {**smoke_block(smoke_v1, smoke_v1["letters"]), "letter_splits": smoke_v1["letter_splits"]}
    if full_complete:
        det_b["metrics"] = {s: v["metrics"] for s, v in full["settings"].items()}
        det_b["paired"] = []
        for stat in ("recall", "fa_per_letter"):
            for s in ["oracle"] + [f"e2e:{p}" for p in ctx["primary"]]:
                if s != "oracle":
                    d = M.paired_delta(_test(full["rows"][s]), _test(full["rows"]["oracle"]), stat, n_boot, seed)
                    det_b["paired"].append({"a": f"LLM judge, end-to-end {s[4:]}", "b": "LLM judge, oracle", "subset": "test", **d})
            d = M.paired_delta(_test(full["rows"]["oracle"]), _test(det_a["rows"]["lexical"]["oracle"]), stat, n_boot, seed)
            det_b["paired"].append({"a": "LLM judge, oracle", "b": "lexical, oracle", "subset": "test", **d})

    causes_path = out / "error_causes.yaml"
    causes = (yaml.safe_load(causes_path.read_text()) or {}) if causes_path.exists() else {}
    primary = max(Mt.MATCHERS, key=lambda m: (det_a["thresholds"][m]["f2"], m == "lexical"))
    err = error_examples(ctx, det_a, primary, int(cfg["error_analysis"]["n_examples"]), int(cfg["error_analysis"]["seed"]), causes)
    err["primary_matcher_rule"] = "chosen as the matcher with the higher F2 on the dev-split letters"
    if full_complete:
        err["llm_judge"] = llm_error_examples(ctx, full["flags"]["oracle"], int(cfg["error_analysis"]["n_examples"]),
                                              int(cfg["error_analysis"]["seed"]), causes)

    results = {
        "meta": {"stage": "Stage 2 (exploratory)", "created": time.strftime("%Y-%m-%dT%H:%M:%S"),
                 "git_commit": _git_commit(), "python": platform.python_version(), "n_boot": n_boot, "seed": seed,
                 "command": " ".join(["python -m consulttrace.stage2.run"] + (sys.argv[1:] if argv is None else list(argv))),
                 "labels": "by construction (the letter writer was told to include / leave out each item); synthetic letters only",
                 "input_sha256": input_hashes(cfg, ctx["systems"]),
                 "config": cfg},
        "dataset": {**ctx["counts"],
                    "filter": "letters whose every (letter, recommendation) pair passes the deterministic number/entity "
                              "check of consulttrace.gen.letters (field `valid`)",
                    "settings": setting_counts(ctx),
                    "stage1_false_positive_unit_types": {s: stage1_fp_types(ctx, s) for s in ctx["settings"] if s != "oracle"},
                    "stage1_decisions": "stored `pred` of results/predictions/<system>/<synthetic split>.jsonl (the "
                                        "synthetic-dev max-F2 threshold of each system, README §5.2)"},
        "detector_a": {k2: v for k2, v in det_a.items() if k2 not in ("scores", "sentences", "rows")},
        "detector_b": det_b,
        "error_analysis": err,
    }
    (out / "stage2_results.json").write_text(json.dumps(results, indent=1, ensure_ascii=False))
    n_units = write_unit_decisions(out / "unit_decisions.jsonl", ctx, det_a, full["flags"] if full_complete else {})
    from consulttrace.stage2 import report

    fig = report.figure(results, out / "figures")
    (out / "stage2_summary.md").write_text(report.summary_md(results, fig))
    log(f"wrote {_rel(out)}/stage2_results.json, stage2_summary.md, unit_decisions.jsonl ({n_units} rows), figures/{fig.name} "
        f"({time.time() - t0:.0f}s)")
    sets = report._metric_sets(results)
    for d, by_setting in sets.items():
        for setting in ["oracle"] + [f"e2e:{s}" for s in ctx["primary"]]:
            r = by_setting.get(setting, {}).get("test")
            if r:
                log(f"  {d:9s} {setting:24s} test: recall {r['recall']:.3f} {[round(x, 3) for x in r['ci95']['recall']]} "
                    f"precision {r['precision']:.3f}  F2 {r['f2']:.3f}  FA/letter {r['fa_per_letter']:.3f}")
    return results


if __name__ == "__main__":
    main()
