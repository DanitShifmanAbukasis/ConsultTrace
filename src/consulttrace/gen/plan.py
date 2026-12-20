"""Build the full generation plan: archetype-level splits, generator assignment and priority order.

Splits (all decided BEFORE any text is generated, so nothing about the test set can leak into design choices):
  * core specialties: archetypes are split 12 train / 2 dev / 2 test per specialty (scenario-disjoint);
    train/dev/test_id notes come from the two training generators (balanced per archetype);
  * test_ood_generator: notes from the held-out generator family, on the core TEST archetypes only (so the only
    difference from test_id is the generator);
  * test_ood_specialty: notes for the two held-out specialties (never used in training), training generators.
Priority: dev/test sets first, then train (so a partial run is still evaluable).

Data v2 (configs/generation_v2.yaml; all keys optional, v1 configs are unaffected):
  split_seed        seed of the archetype split (v2 = the v1 seed, so train/dev/test archetypes are exactly v1's)
  generate_splits   only these splits are planned (v2: train + dev; the synthetic test splits stay v1)
  style_exemplars   the exemplar pool is built once (prompts.build_exemplar_pool: unlabelled MTSamples consults only)
and the sampler knobs documented in gen/scenario.py.

Usage:
    PYTHONPATH=src .venv/bin/python -m consulttrace.gen.plan --config configs/generation_v1.yaml --out data/synthetic/v1/scenarios.jsonl
"""
from __future__ import annotations

import argparse
import collections
import hashlib
import json
from pathlib import Path

import numpy as np
import yaml

from consulttrace import kb as kbmod
from consulttrace.gen.scenario import sample_scenario

PRIORITY = {"dev": 1, "test_id": 1, "test_ood_specialty": 2, "test_ood_generator": 3, "train": 4}
V2_KEYS = ("split_seed", "generate_splits", "style_exemplars", "prompt_version", "id_prefix", "kb_corrections_at_sampling",
           "inpatient_plan_total", "generic_inpatient_plan", "lengths", "distractor_phrasings")


def _rng(seed: int, *keys: str) -> np.random.Generator:
    return np.random.default_rng(int(hashlib.md5("|".join([str(seed), *keys]).encode()).hexdigest()[:8], 16))


def archetype_splits(cfg: dict, kbs: dict) -> dict[str, str]:
    out = {}
    sp = cfg["core"]["archetype_split"]
    for spec in cfg["core"]["specialties"]:
        ids = sorted(a["id"] for a in kbs[spec]["archetypes"])
        _rng(cfg.get("split_seed", cfg["seed"]), "split", spec).shuffle(ids)
        n_dev, n_test = sp["dev"], sp["test"]
        for i, aid in enumerate(ids):
            out[aid] = "dev" if i < n_dev else ("test_id" if i < n_dev + n_test else "train")
    for spec in cfg["heldout_specialties"]["specialties"]:
        for a in kbs[spec]["archetypes"]:
            out[a["id"]] = "test_ood_specialty"
    return out


def build(cfg: dict) -> tuple[list[dict], dict]:
    kbs = kbmod.load_all()
    asplit = archetype_splits(cfg, kbs)
    scens: list[dict] = []
    counters = collections.Counter()
    tg = cfg["train_generators"]
    keep = set(cfg.get("generate_splits") or PRIORITY)
    pool, pool_info = None, None
    if cfg.get("style_exemplars"):
        from consulttrace.gen.prompts import build_exemplar_pool
        pool, pool_info = build_exemplar_pool(cfg["style_exemplars"])

    def add(spec: str, arch: dict, split: str, generator: str, k: int) -> None:
        if split not in keep:
            return
        rng = _rng(cfg["seed"], "scen", arch["id"], split, generator, str(k))
        idx = counters[spec]
        counters[spec] += 1
        s = sample_scenario(kbs[spec], arch, idx, rng, cfg, exemplar_pool=pool)
        s.update({"split": split, "generator": generator, "priority": PRIORITY[split]})
        scens.append(s)

    for spec in cfg["core"]["specialties"]:
        for arch in kbs[spec]["archetypes"]:
            split = asplit[arch["id"]]
            for k in range(cfg["core"]["notes_per_archetype"]):
                add(spec, arch, split, tg[k % len(tg)], k)
            if split == "test_id":
                for k in range(cfg["heldout_generator_test"]["notes_per_archetype"]):
                    add(spec, arch, "test_ood_generator", cfg["heldout_generator"], 1000 + k)
    for spec in cfg["heldout_specialties"]["specialties"]:
        for arch in kbs[spec]["archetypes"]:
            for k in range(cfg["heldout_specialties"]["notes_per_archetype"]):
                add(spec, arch, "test_ood_specialty", tg[k % len(tg)], k)
    order = np.arange(len(scens))
    _rng(cfg["seed"], "order").shuffle(order)
    for o, i in enumerate(order):
        scens[i]["order"] = int(o)
    summary = {
        "n_scenarios": len(scens),
        "by_split": dict(collections.Counter(s["split"] for s in scens)),
        "by_generator": dict(collections.Counter(s["generator"] for s in scens)),
        "by_split_specialty": {f"{k[0]}|{k[1]}": v for k, v in collections.Counter((s["split"], s["specialty"]) for s in scens).items()},
        "archetype_split": asplit,
        "n_items": sum(len(s["items"]) for s in scens),
        "n_critical_items": sum(it["label"] == "CRITICAL" for s in scens for it in s["items"]),
    }
    if any(k in cfg for k in V2_KEYS):  # v2 statistics only, so a v1 plan_summary.json stays as it was
        n_crit, n_ip = summary["n_critical_items"], sum(it["label"] == "INPATIENT_PLAN" for s in scens for it in s["items"])
        summary["v2"] = {
            "generate_splits": sorted(keep), "split_seed": cfg.get("split_seed", cfg["seed"]), "seed": cfg["seed"],
            "prompt_version": cfg.get("prompt_version"),
            "n_inpatient_plan_items": n_ip, "planned_inpatient_plan_per_critical": round(n_ip / max(1, n_crit), 4),
            "inpatient_plan_items_by_origin": dict(collections.Counter(it.get("origin", "kb") for s in scens for it in s["items"]
                                                                       if it["label"] == "INPATIENT_PLAN")),
            "planned_explicit_post_discharge_cue": round(float(np.mean([it["explicit_post_discharge_cue"] for s in scens
                                                                        for it in s["items"] if it["label"] == "CRITICAL"] or [0])), 4),
            "planned_explicit_inpatient_cue": round(float(np.mean([it["explicit_inpatient_cue"] for s in scens for it in s["items"]
                                                                   if it["label"] == "INPATIENT_PLAN"] or [0])), 4),
            "items_per_note": round(summary["n_items"] / max(1, len(scens)), 3),
            "length_targets": dict(collections.Counter(s["style"]["length"] for s in scens)),
            "exemplar_pool": pool_info,
            "exemplars_per_note": dict(collections.Counter(len(s.get("style_exemplars", [])) for s in scens)),
            "exemplar_sources_used": len({e["source_id"] for s in scens for e in s.get("style_exemplars", [])}),
        }
    return scens, summary


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    cfg = yaml.safe_load(open(a.config))
    scens, summary = build(cfg)
    if "v2" in summary:
        cfg_path, root = Path(a.config).resolve(), Path(__file__).resolve().parents[3]
        summary["v2"]["config"] = str(cfg_path.relative_to(root)) if cfg_path.is_relative_to(root) else cfg_path.name
        summary["v2"]["config_sha256"] = hashlib.sha256(cfg_path.read_bytes()).hexdigest()
    out = Path(a.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    with open(out, "w", encoding="utf-8") as fh:
        for s in scens:
            fh.write(json.dumps(s, ensure_ascii=False) + "\n")
    (out.parent / "plan_summary.json").write_text(json.dumps(summary, indent=1))
    print(json.dumps({k: v for k, v in summary.items() if k not in ("archetype_split", "by_split_specialty")}, indent=1))


if __name__ == "__main__":
    main()
