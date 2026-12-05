"""Stage 2 data: discharge letters with known omissions (labels by construction).

For a kept consultation note, two letters are written by a model from a DIFFERENT family than the note's generator:
  * complete  - conveys every critical recommendation of the note;
  * omission  - silently omits 1-2 critical recommendations (at least one is kept).
Both letters also copy in some background (planted history / ruled-out / in-hospital items) - the real-world
"noise copied into the letter" failure mode. Each (letter, recommendation) pair is labelled PRESERVED / OMITTED.

Deterministic validation: every number of a PRESERVED recommendation must appear in the letter; for OMITTED ones,
the recommendation's distinctive numbers + entity must NOT co-occur in the same letter sentence.

Usage:
    PYTHONPATH=src .venv/bin/python -m consulttrace.gen.letters --n-notes 200 --out data/synthetic/v1/letters
"""
from __future__ import annotations

import argparse
import collections
import hashlib
import json
import random
import re
import time
from pathlib import Path

import yaml

from consulttrace.gen.llm import LocalLLM

ROOT = Path(__file__).resolve().parents[3]
PROMPT_VERSION = "letter_v1"
LETTER_WRITER = {"gemma-4-26b-a4b": "gpt-oss-120b", "gpt-oss-120b": "gemma-4-26b-a4b", "qwen3.6-35b-a3b": "gemma-4-26b-a4b"}
NUM = re.compile(r"\d+(?:\.\d+)?")

SYSTEM = """You are a hospitalist writing the discharge letter that goes to the patient's primary-care physician (PCP). You follow content instructions exactly.

Write a realistic, de-identified discharge letter (200-350 words) with short sections such as: greeting ("Dear Dr. X,"), reason for admission, diagnoses, brief hospital course (including the specialist consultation), discharge medications, and follow-up / recommendations for the PCP.

CONTENT RULES
- RECOMMENDATIONS TO INCLUDE: convey every one of them clearly to the PCP (paraphrasing is fine; keep every drug, dose, frequency, test and timeframe).
- RECOMMENDATIONS TO LEAVE OUT (if any): do not mention them at all, in any wording - not the action, not the drug/test, not the timeframe.
- BACKGROUND TO MENTION: weave these facts into the history/hospital course as background, NOT as instructions to the PCP.
- Do not invent any other recommendations, follow-ups, tests or medication changes.
Output only the letter text."""

USER = """PATIENT: {age}-year-old {sex}; {admission_context}; {specialty} consultation for {consult_question}.

RECOMMENDATIONS TO INCLUDE:
{include}

RECOMMENDATIONS TO LEAVE OUT:
{omit}

BACKGROUND TO MENTION:
{background}"""


def _sig_numbers(text: str) -> list[str]:
    return [n for n in NUM.findall(text.replace(",", ""))]


def check(letter: str, item_sentence: str, entity: str, status: str) -> bool:
    low = letter.lower()
    nums = _sig_numbers(item_sentence)
    if status == "PRESERVED":
        return all(n in low for n in nums) and (bool(nums) or entity.lower().split()[0] in low)
    # OMITTED: no letter sentence contains the entity together with the item's numbers
    ent = entity.lower().split()[0]
    for sent in re.split(r"(?<=[.!?])\s+|\n", low):
        if ent in sent and (not nums or all(n in sent for n in nums)):
            return False
    return True


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--notes", default=str(ROOT / "data" / "synthetic" / "v1" / "notes_final.jsonl"))
    ap.add_argument("--scenarios", default=str(ROOT / "data" / "synthetic" / "v1" / "scenarios.jsonl"))
    ap.add_argument("--n-notes", type=int, default=200)
    ap.add_argument("--out", default=str(ROOT / "data" / "synthetic" / "v1" / "letters"))
    ap.add_argument("--seed", type=int, default=20261128)
    a = ap.parse_args()
    mcfg = yaml.safe_load(open(ROOT / "configs" / "models.yaml"))["generators"]
    scen = {json.loads(l)["scenario_id"]: json.loads(l) for l in open(a.scenarios)}
    notes = [json.loads(l) for l in open(a.notes)]
    notes = [n for n in notes if n.get("final_status") == "keep" and sum(it["label"] == "CRITICAL" for it in n["items"]) >= 2]
    rng = random.Random(a.seed)
    # stratified sample: evaluation splits first (dev/test), then train
    by_split = collections.defaultdict(list)
    for n in notes:
        by_split[scen[n["note_id"]]["split"]].append(n)
    order = ["dev", "test_id", "test_ood_generator", "test_ood_specialty", "train"]
    per = max(1, a.n_notes // len(order))
    chosen = []
    for sp in order:
        pool = sorted(by_split.get(sp, []), key=lambda n: n["note_id"])
        rng.shuffle(pool)
        chosen += pool[:per]
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    jobs = []
    for n in chosen:
        s = scen[n["note_id"]]
        crit = [it for it in n["items"] if it["label"] == "CRITICAL"]
        bg = [it for it in n["items"] if it["label"] != "CRITICAL"]
        k = 1 if len(crit) <= 2 else rng.choice([1, 2])
        omit_ids = {it["item_id"] for it in rng.sample(crit, k)}
        bgs = rng.sample(bg, min(len(bg), rng.choice([2, 3])))
        for variant in ("complete", "omission"):
            inc = [it for it in crit if variant == "complete" or it["item_id"] not in omit_ids]
            om = [] if variant == "complete" else [it for it in crit if it["item_id"] in omit_ids]
            user = USER.format(age=s["age"], sex=s["sex"], admission_context=s["admission_context"],
                               specialty=s["specialty_display"], consult_question=s["consult_question"],
                               include="\n".join(f"- {it['item_sentence']}" for it in inc),
                               omit="\n".join(f"- {it['item_sentence']}" for it in om) or "(none)",
                               background="\n".join(f"- {it['item_sentence']}" for it in bgs))
            jobs.append({"letter_id": f"{n['note_id']}-{variant}", "note_id": n["note_id"], "variant": variant,
                         "split": s["split"], "writer": LETTER_WRITER[n["generator"]], "user": user,
                         "items": [{"item_id": it["item_id"], "type": it["type"], "entity": it["entity"],
                                    "item_sentence": it["item_sentence"],
                                    "status": "OMITTED" if it["item_id"] in {x["item_id"] for x in om} else "PRESERVED"}
                                   for it in crit],
                         "background_item_ids": [it["item_id"] for it in bgs]})
    path = out / "letters_raw.jsonl"
    done = {json.loads(l)["letter_id"] for l in open(path)} if path.exists() else set()
    jobs = [j for j in jobs if j["letter_id"] not in done]
    print(f"letters to write: {len(jobs)}", flush=True)
    for writer in sorted({j["writer"] for j in jobs}):
        js = [j for j in jobs if j["writer"] == writer]
        cfg = mcfg[writer]
        llm = LocalLLM(cfg["repo"], reasoning_effort=cfg.get("reasoning_effort", "low"))
        bs = 24
        for b in range(0, len(js), bs):
            batch = js[b:b + bs]
            seed = int(hashlib.sha1(batch[0]["letter_id"].encode()).hexdigest()[:6], 16)
            texts, st = llm.generate([(SYSTEM, j["user"]) for j in batch], max_tokens=1800 if "gpt-oss" in cfg["repo"] else 900,
                                     temp=0.7, top_p=0.95, seed=seed, batch_size=len(batch))
            with open(path, "a", encoding="utf-8") as fh:
                for j, t in zip(batch, texts):
                    j2 = dict(j)
                    j2.update({"letter": t, "model_repo": cfg["repo"], "prompt_version": PROMPT_VERSION, "system": SYSTEM,
                               "timestamp": time.strftime("%Y-%m-%dT%H:%M:%S")})
                    for it in j2["items"]:
                        it["check_pass"] = check(t, it["item_sentence"], it["entity"], it["status"])
                    j2["valid"] = all(it["check_pass"] for it in j2["items"])
                    fh.write(json.dumps(j2, ensure_ascii=False) + "\n")
            print(f"[{time.strftime('%H:%M:%S')}] {writer}: {b + len(batch)}/{len(js)} letters  batch {st['seconds']:.0f}s", flush=True)
        del llm
    rows = [json.loads(l) for l in open(path)]
    summ = {"letters": len(rows), "valid": sum(r["valid"] for r in rows),
            "pairs_note_letter_rec": sum(len(r["items"]) for r in rows),
            "omitted_recs": sum(it["status"] == "OMITTED" for r in rows for it in r["items"]),
            "by_variant": dict(collections.Counter(r["variant"] for r in rows)),
            "valid_by_writer": {w: f"{sum(r['valid'] for r in rows if r['writer'] == w)}/{sum(r['writer'] == w for r in rows)}"
                                for w in sorted({r['writer'] for r in rows})}}
    (out / "letters_summary.json").write_text(json.dumps(summ, indent=1))
    print(json.dumps(summ, indent=1))


if __name__ == "__main__":
    main()
