"""Detector (b): LLM judge with a local MLX model (default: Mistral-Small-3.2-24B-Instruct-2506, 4-bit).

One prompt per (letter, recommendation list): the discharge letter and the numbered recommendations (oracle: the
note's gold critical statements; end-to-end: the statements a Stage-1 system predicted CRITICAL). The model answers one
JSON object {"<number>": "PRESERVED" | "OMITTED"}. Greedy decoding (temperature 0).

Prompt versions (both kept for provenance; `CURRENT` is used):
  * omission_judge_v1 - told the judge that a mention "only as something already done in hospital" does not preserve a
    recommendation. Superseded after the 5-letter smoke test: this contradicts the dataset's rule A1 (an in-hospital
    first dose of a drug that continues after discharge is CRITICAL; 109 of the 1,186 pairs are look-alike items
    relabelled CRITICAL by the KB correction, about 96 of them in-hospital starts or first doses) and both
    false alarms of the smoke test were items of this kind.
  * omission_judge_v2 - a recommendation is preserved if its content appears anywhere in the letter (follow-up
    section, discharge medications or hospital course); the same drug/test with different details or within a different
    statement (history, another instruction) does not count.

Resumable cache (JSONL, one record per prompt, appended after each batch): the key is the SHA-256 of the model, the
decoding parameters and the full prompt, so identical prompts (e.g. an end-to-end list equal to the gold list) are
generated once. Jobs are ordered deterministically and cut into fixed batches; a batch is skipped only when every prompt
in it is cached, so an interrupted run recomputes exactly the batches it would have computed (batched inference is not
guaranteed to be batch-invariant).
"""
from __future__ import annotations

import hashlib
import json
import os
import re
import time
from pathlib import Path

from consulttrace.stage2.data import Letter, Unit

_FORMAT = ("Judge every recommendation separately; do not assume any particular number of omissions. Reply with one JSON "
           "object only, mapping each recommendation number (as a string) to \"PRESERVED\" or \"OMITTED\", for example "
           "{\"1\": \"PRESERVED\", \"2\": \"OMITTED\"}. No other text.")

SYSTEM_V1 = """You are a careful clinical documentation reviewer. You check whether a hospital discharge letter passes on a specialist's post-discharge recommendations to the patient's primary-care physician (PCP).

You receive the discharge letter and a numbered list of recommendations taken from the specialist's consultation note. For EACH recommendation decide:
- "PRESERVED": the letter conveys this recommendation to the PCP - the same action (medication, test, visit, monitoring or restriction), in any wording. Paraphrases, abbreviations and a different place in the letter are fine.
- "OMITTED": the letter does not convey this recommendation. Mentioning the same drug, test or condition only as history, as something already done in hospital, or within a different instruction does not count as conveying it.

""" + _FORMAT

SYSTEM_V2 = """You are a careful clinical documentation reviewer. You check whether a hospital discharge letter passes on the recommendations of a specialist consultation to the patient's primary-care physician (PCP).

You receive the discharge letter and a numbered list of recommendations taken from the specialist's consultation note. For EACH recommendation decide:
- "PRESERVED": the letter contains this recommendation - the same drug, test, visit, monitoring or restriction with its key details (dose, timing, condition) - in any wording and in any part of the letter (follow-up section, discharge medications or hospital course). Paraphrases and abbreviations are fine.
- "OMITTED": the letter does not contain this recommendation. A mention of the same drug, test or condition with different details or as part of a different statement (for example past history, or another instruction) does not count.

""" + _FORMAT

USER = """DISCHARGE LETTER:
<<<
{letter}
>>>

RECOMMENDATIONS FROM THE CONSULTATION NOTE:
{recommendations}

For each of the {n} recommendations, answer PRESERVED or OMITTED as one JSON object."""

PROMPTS = {"omission_judge_v1": (SYSTEM_V1, USER), "omission_judge_v2": (SYSTEM_V2, USER)}
CURRENT = "omission_judge_v2"
PROMPT_VERSION = CURRENT


def prompt_sha256(version: str = CURRENT) -> str:
    system, user = PROMPTS[version]
    payload = json.dumps({"version": version, "system": system, "user": user}, sort_keys=True)
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


def build_user(letter_text: str, recommendations: list[str], version: str = CURRENT) -> str:
    recs = "\n".join(f"{i}. {t}" for i, t in enumerate(recommendations, 1))
    return PROMPTS[version][1].format(letter=letter_text.strip(), recommendations=recs, n=len(recommendations))


def job_key(model_id: str, decoding: dict, system: str, user: str) -> str:
    payload = json.dumps({"model": model_id, "decoding": decoding, "system": system, "user": user}, sort_keys=True)
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


def _label(v) -> str | None:
    v = str(v).upper()
    if "OMIT" in v:
        return "OMITTED"
    if "PRESERV" in v:
        return "PRESERVED"
    return None


def parse_answer(text: str, n: int) -> dict[int, str | None]:
    """{1..n: PRESERVED | OMITTED | None}; None = no usable answer for that recommendation."""
    t = re.sub(r"```(?:json)?", "", text or "")
    ans: dict[int, str | None] = {}
    m = re.search(r"\{.*\}", t, re.S)
    if m:
        try:
            obj = json.loads(m.group(0))
        except json.JSONDecodeError:
            obj = None
        if isinstance(obj, dict):
            for k, v in obj.items():
                km = re.search(r"\d+", str(k))
                if km:
                    ans[int(km.group())] = _label(v)
    if not any(ans.values()):
        for k, v in re.findall(r"\"?(\d+)\"?\s*[:=\-]\s*\"?(PRESERVED|OMITTED)", t, re.I):
            ans.setdefault(int(k), v.upper())
    return {i: ans.get(i) for i in range(1, n + 1)}


def model_id(cfg: dict) -> str:
    return f"{cfg['repo']}@{cfg.get('revision') or 'latest'}"


def decoding(cfg: dict) -> dict:
    return {"temperature": float(cfg.get("temperature", 0.0)), "top_p": float(cfg.get("top_p", 1.0)),
            "max_tokens": int(cfg.get("max_tokens", 400)), "prefix_cache": bool(cfg.get("prefix_cache", False))}


def plan_jobs(letters: dict[str, Letter], settings: dict[str, dict[str, list[Unit]]], setting_names: list[str],
              cfg: dict, letter_ids: set[str] | None = None, version: str = CURRENT
              ) -> tuple[list[dict], dict[tuple[str, str], str | None]]:
    """Unique prompts (deterministic order: prompt length, then key) and (setting, letter_id) -> key
    (None: no recommendation to judge, nothing is flagged)."""
    mid, dec = model_id(cfg), decoding(cfg)
    system = PROMPTS[version][0]
    jobs: dict[str, dict] = {}
    keymap: dict[tuple[str, str], str | None] = {}
    for setting in setting_names:
        for lid in sorted(settings[setting]):
            if letter_ids is not None and lid not in letter_ids:
                continue
            units = settings[setting][lid]
            if not units:
                keymap[(setting, lid)] = None
                continue
            user = build_user(letters[lid].text, [u.text for u in units], version)
            key = job_key(mid, dec, system, user)
            keymap[(setting, lid)] = key
            jobs.setdefault(key, {"key": key, "letter_id": lid, "setting": setting, "n_recs": len(units), "user": user,
                                  "system": system, "prompt_version": version})
    ordered = sorted(jobs.values(), key=lambda j: (len(j["user"]), j["key"]))
    return ordered, keymap


def load_cache(path: str | Path) -> dict[str, dict]:
    out: dict[str, dict] = {}
    p = Path(path)
    if p.exists():
        with open(p, encoding="utf-8") as fh:
            for line in fh:
                if line.strip():
                    try:
                        r = json.loads(line)
                    except json.JSONDecodeError:
                        continue  # a line cut by an interrupted write; its batch is recomputed
                    out[r["key"]] = r
    return out


def resolve_model_path(cfg: dict) -> str:
    """Local snapshot of the pinned revision (offline); the repo id itself when no revision is pinned."""
    os.environ["HF_HUB_OFFLINE"] = "1"
    if not cfg.get("revision"):
        return cfg["repo"]
    from huggingface_hub import snapshot_download

    return snapshot_download(repo_id=cfg["repo"], revision=cfg["revision"], local_files_only=True)


def make_batches(jobs: list[dict], batch_size: int) -> list[list[dict]]:
    """Fixed batches: consecutive slices of the full, deterministically ordered job list."""
    return [jobs[i:i + batch_size] for i in range(0, len(jobs), batch_size)]


def pending_batches(batches: list[list[dict]], cached: set[str]) -> list[int]:
    """Indices of the batches with at least one uncached prompt (such a batch is recomputed whole)."""
    return [i for i, b in enumerate(batches) if any(j["key"] not in cached for j in b)]


def run_jobs(jobs: list[dict], cfg: dict, cache_path: str | Path, log=print, llm=None) -> dict:
    """Generate every uncached prompt in fixed batches; append each finished batch to the cache. Returns run stats."""
    cache_path = Path(cache_path)
    cache_path.parent.mkdir(parents=True, exist_ok=True)
    cache = load_cache(cache_path)
    bs = int(cfg.get("batch_size", 8))
    chunks = make_batches(jobs, bs)
    todo = pending_batches(chunks, set(cache))
    stats = {"jobs": len(jobs), "batches": len(chunks), "batches_to_run": len(todo), "generated": 0, "seconds": 0.0,
             "load_seconds": None}
    log(f"LLM judge: {len(jobs)} prompts, {len(chunks)} batches of <= {bs}, {len(todo)} to run -> {cache_path.name}")
    if not todo:
        return stats
    dec = decoding(cfg)
    if llm is None:
        path = resolve_model_path(cfg)
        from consulttrace.gen.llm import LocalLLM

        llm = LocalLLM(path)
        stats["load_seconds"] = llm.load_seconds
        log(f"loaded {cfg['repo']} ({cfg.get('revision')}) in {llm.load_seconds:.0f}s")
    t_start = time.time()
    for n_done, ci in enumerate(todo, 1):
        chunk = chunks[ci]
        texts, st = llm.generate([(j["system"], j["user"]) for j in chunk], max_tokens=dec["max_tokens"],
                                 temp=dec["temperature"], top_p=dec["top_p"], seed=0, batch_size=len(chunk),
                                 prefix_cache=dec["prefix_cache"])
        now = time.strftime("%Y-%m-%dT%H:%M:%S")
        with open(cache_path, "a", encoding="utf-8") as fh:
            for j, t, n_in, n_out in zip(chunk, texts, st["n_prompt_tokens"], st["n_output_tokens"]):
                if j["key"] in cache:
                    continue
                ans = parse_answer(t, j["n_recs"])
                rec = {"key": j["key"], "letter_id": j["letter_id"], "setting": j["setting"], "n_recs": j["n_recs"],
                       "response": t, "answers": {str(k): v for k, v in ans.items()},
                       "parsed_all": all(v is not None for v in ans.values()), "n_prompt_tokens": n_in,
                       "n_output_tokens": n_out, "batch_index": ci, "batch_size": len(chunk),
                       "batch_seconds": round(st["seconds"], 3), "model_repo": cfg["repo"],
                       "model_revision": cfg.get("revision"), "decoding": dec, "prompt_version": j["prompt_version"],
                       "prompt_sha256": prompt_sha256(j["prompt_version"]), "timestamp": now}
                cache[j["key"]] = rec
                fh.write(json.dumps(rec, ensure_ascii=False) + "\n")
            fh.flush()
            os.fsync(fh.fileno())
        stats["generated"] += len(chunk)
        stats["seconds"] += st["seconds"]
        eta = (time.time() - t_start) / n_done * (len(todo) - n_done)
        log(f"[{time.strftime('%H:%M:%S')}] batch {n_done}/{len(todo)} ({len(chunk)} prompts) {st['seconds']:.1f}s, "
            f"ETA {eta / 60:.1f} min")
    return stats


def decisions(cache: dict[str, dict], keymap: dict[tuple[str, str], str | None], setting: str,
              units: dict[str, list[Unit]]) -> tuple[dict[str, list[bool]], dict[str, int], list[str]]:
    """Flags per letter (True = OMITTED) from cached answers; unanswered recommendations are not flagged.
    Returns (flags, unanswered counts, letters without a cached answer)."""
    flags, unanswered, missing = {}, {}, []
    for lid, us in units.items():
        if (setting, lid) not in keymap:
            continue
        key = keymap[(setting, lid)]
        if key is None:
            flags[lid], unanswered[lid] = [], 0
            continue
        rec = cache.get(key)
        if rec is None:
            missing.append(lid)
            continue
        ans = parse_answer(rec["response"], len(us))
        flags[lid] = [ans[i] == "OMITTED" for i in range(1, len(us) + 1)]
        unanswered[lid] = sum(v is None for v in ans.values())
    return flags, unanswered, missing
