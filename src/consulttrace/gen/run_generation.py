"""Run note generation as one priority-ordered, resume-capable queue over several generator models.

Every sample is logged with scenario id, generator, model repo, prompt version, the full prompt, sampling
parameters, seed, raw output and timing (synthetic-data guide step 7: "save everything about each example").

The prompt template is chosen per scenario (`prompt_version`, absent = note_v3) and logged with every sample.
--gen-config <generation config> applies its `generator_params` (e.g. a larger max_tokens for data v2) on top of
configs/models.yaml; the parameters actually used are logged in `params`.

Usage:
    PYTHONPATH=src .venv/bin/python -m consulttrace.gen.run_generation \
        --scenarios data/synthetic/v1/scenarios.jsonl --out-dir data/synthetic/v1/raw [--generators a,b] \
        [--override-generator g] [--limit N] [--batch-size 32] [--gen-config configs/generation_v2.yaml]
"""
from __future__ import annotations

import argparse
import collections
import hashlib
import json
import time
from pathlib import Path

import yaml

from consulttrace.gen import prompts
from consulttrace.gen.llm import LocalLLM

ROOT = Path(__file__).resolve().parents[3]


def load_models_cfg() -> dict:
    return yaml.safe_load(open(ROOT / "configs" / "models.yaml"))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--scenarios", required=True)
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--generators", default="", help="comma-separated subset of generators to run")
    ap.add_argument("--override-generator", default="", help="pilot mode: run ALL scenarios with this generator")
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--batch-size", type=int, default=0)
    ap.add_argument("--ids-file", default="", help="only (re)generate these scenario ids")
    ap.add_argument("--attempt", type=int, default=1, help="attempt number (new seed per attempt)")
    ap.add_argument("--priority", type=int, default=0, help="only scenarios of this priority tier")
    ap.add_argument("--gen-config", default="", help="generation config whose generator_params override models.yaml")
    a = ap.parse_args()
    gcfg = load_models_cfg()["generators"]
    if a.gen_config:
        for g, over in (yaml.safe_load(open(a.gen_config)).get("generator_params") or {}).items():
            gcfg[g] = {**gcfg[g], **over}
    scens = [json.loads(l) for l in open(a.scenarios)]
    if a.override_generator:
        for s in scens:
            s["generator"] = a.override_generator
    allowed = set(filter(None, a.generators.split(","))) or {s["generator"] for s in scens}
    out_dir = Path(a.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    done = collections.defaultdict(set)
    for p in out_dir.glob("*.jsonl"):
        for l in open(p):
            r = json.loads(l)
            if r.get("attempt", 1) == a.attempt:
                done[r["generator"]].add(r["scenario_id"])
    ids = set(open(a.ids_file).read().split()) if a.ids_file else None
    todo = [s for s in scens if s["generator"] in allowed and s["scenario_id"] not in done[s["generator"]]
            and (ids is None or s["scenario_id"] in ids) and (not a.priority or s.get("priority") == a.priority)]
    todo.sort(key=lambda s: (s.get("priority", 9), s.get("order", 0)))
    if a.limit:
        todo = todo[: a.limit]
    print(f"queue: {len(todo)} to generate ({collections.Counter(s['generator'] for s in todo)})", flush=True)
    loaded: dict[str, LocalLLM] = {}
    t_start, n_done = time.time(), 0
    while todo:
        g = todo[0]["generator"]
        cfg = gcfg[g]
        bs = a.batch_size or cfg.get("batch_size", 32)
        batch = [s for s in todo if s["generator"] == g][:bs]
        ids = {s["scenario_id"] for s in batch}
        todo = [s for s in todo if not (s["generator"] == g and s["scenario_id"] in ids)]
        if g not in loaded:
            if len(loaded) >= 2:
                loaded.pop(next(iter(loaded)))
            loaded[g] = LocalLLM(cfg["repo"], reasoning_effort=cfg.get("reasoning_effort", "low"))
            print(f"loaded {cfg['repo']} in {loaded[g].load_seconds:.0f}s", flush=True)
        llm = loaded[g]
        params = {k: cfg[k] for k in ("temperature", "top_p", "max_tokens") if k in cfg}
        pairs = [prompts.render(s) for s in batch]
        seed = int(hashlib.sha1(f"{batch[0]['scenario_hash']}-{a.attempt}".encode()).hexdigest()[:6], 16)
        texts, st = llm.generate(pairs, max_tokens=params.get("max_tokens", 1600), temp=params.get("temperature", 0.8),
                                 top_p=params.get("top_p", 0.95), seed=seed, batch_size=len(batch))
        with open(out_dir / f"{g}.jsonl", "a", encoding="utf-8") as fh:
            for s, (sys_p, user_p), txt, n_in, n_out in zip(batch, pairs, texts, st["n_prompt_tokens"], st["n_output_tokens"]):
                fh.write(json.dumps({
                    "scenario_id": s["scenario_id"], "generator": g, "model_repo": cfg["repo"],
                    "prompt_version": prompts.version_of(s), "system": sys_p, "user": user_p, "params": params,
                    "seed": seed, "attempt": a.attempt, "output": txt, "n_prompt_tokens": n_in, "n_cached_prefix": st["n_cached_prefix"],
                    "n_output_tokens": n_out, "batch_seconds": st["seconds"], "batch_size": len(batch),
                    "timestamp": time.strftime("%Y-%m-%dT%H:%M:%S"),
                }, ensure_ascii=False) + "\n")
        n_done += len(batch)
        el = time.time() - t_start
        print(f"[{time.strftime('%H:%M:%S')}] {g}: +{len(batch)} (total {n_done}, left {len(todo)})  batch {st['seconds']:.0f}s  "
              f"{st['throughput_tok_s']:.1f} tok/s  eta {el / n_done * len(todo) / 3600:.1f} h", flush=True)


if __name__ == "__main__":
    main()
