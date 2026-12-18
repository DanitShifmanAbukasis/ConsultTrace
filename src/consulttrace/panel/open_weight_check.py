"""Open-weight check of the AI judge panel: round 0 of the five judges re-run with Mistral-Small-3.2-24B on the real_dev
packets, aggregated by the panel's round-0 rule and compared with the frozen Claude-panel labels and the silver labels.

EXPLORATORY, POST HOC, REAL_DEV ONLY; CHANGES NO REGISTERED DECISION. Registered as optional in
configs/primary_comparisons.yaml (final_analysis_amendment_2 -> other: "optional exploratory open-weight panel check
(Mistral-Small-3.2-24B, same prompts, real_dev only)") and run after the panel labels were frozen; no threshold, model
choice or metric of the registered analysis uses it. real_test is never read: the notes come from the real_dev round-0
packets, and only the 1,256 real_dev statement ids are looked up in the label files.

The same as the panel's round 0 (docs/panel_protocol.md)
  prompt      prompts/panel/judge_<role>.md, verbatim, as the system message (SHA-256 = the one in the round-0 key)
  notes       data/real/panel/dev/packets/batch_NN.md (SHA-256 = packets/key.json); the statements read back from a
              packet must reproduce the note's SHA-256 recorded in the key
  answers     one JSON line per statement (statement_id, label, subtype, confidence, reason), checked by the panel
              validator (consulttrace.panel.validate.validate_lines)
  rule        the round-0 majority of the five judges, consulttrace.panel.common.decide: unanimous; >= 3 of 5; else
              the binary-majority side with the tie-break precedence; CRITICAL subtype by plurality. No deliberation.
  statistics  consulttrace.panel.stats (compare, cohen_kappa, fleiss_kappa)
Differences
  * a chat model without tools instead of an agentic sub-agent: the judge prompt is the system message, the user message
    is the launch message adapted to a chat (no files or tools: the packet is in the message, the reply is the output
    file, the validator is run on the reply) followed by the packet;
  * one note per call: a packet of five notes needs one answer of 264-353 JSON lines (about 15-20k output tokens) in a
    single greedy pass of a 24B model, so each note is sent as a one-note packet rendered by
    consulttrace.panel.packets.render_packet (the packet's title line, instructions and note body);
  * one retry per call: when the validator finds missing, invalid or duplicate answers, the model gets the validator's
    report (as the judges did) and answers only those ids; answers still missing are recorded as unanswered, never
    imputed, and a statement without all five answers gets no open-weight panel label (left out of the comparisons);
  * model mlx-community/Mistral-Small-3.2-24B-Instruct-2506-4bit at the revision pinned in configs/model_revisions.yaml
    (the Stage-2 LLM judge, configs/stage2.yaml), loaded by consulttrace.gen.llm.LocalLLM (MLX buffer cache capped by
    CT_MLX_CACHE_GB); greedy decoding (temperature 0), seed 0, continuous batching in a fixed job order, no prefix cache.

Outputs
  build/panel_open_weight/ (git-ignored: reasons may quote the notes)
    responses.jsonl                every model reply (one line per call) with token counts and finish reason
    round0/<judge>/batch_NN.jsonl  the validated answers per judge and packet (the panel's layout and answer format)
    labels.jsonl                   the open-weight round-0 majority labels and votes (text-free)
    run_log.jsonl                  timing and token statistics of every generation pass
  results/final/panel_open_weight_check.json and .md (text-free: counts, kappas, confusion, per-role table, runtime)

Usage:
  PYTHONPATH=src .venv/bin/python -u -m consulttrace.panel.open_weight_check                # run; resumes from the cache
  PYTHONPATH=src .venv/bin/python -u -m consulttrace.panel.open_weight_check --no-generate  # outputs from the cache only
  PYTHONPATH=src .venv/bin/python -u -m consulttrace.panel.open_weight_check --pilot 1      # first note only, to pilot/
"""
from __future__ import annotations

import argparse
import collections
import itertools
import json
import platform
import random
import re
import sys
import time
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path

from consulttrace.panel import stats as pst
from consulttrace.panel.common import (JUDGES, LABELS, ROLE_TITLES, ROOT, Decision, Phase, PanelError, batch_name,
                                       decide, judge_prompt, json_bytes, jsonl_bytes, key_statement_ids, note_digest,
                                       now, read_json, read_jsonl, read_key, render_note, sha256_bytes, sha256_file,
                                       show)
from consulttrace.panel.packets import render_packet
from consulttrace.panel.validate import Report, validate_file, validate_lines

VERSION = "panel_open_weight_check_v1"
SCOPE = "exploratory, post-hoc, real_dev only; changes no registered decision"
REGISTRATION = ("configs/primary_comparisons.yaml, final_analysis_amendment_2.other: \"optional exploratory open-weight "
                "panel check (Mistral-Small-3.2-24B, same prompts, real_dev only)\"")
STAGE2_CONFIG = "configs/stage2.yaml"  # llm_judge: model_key, repo and pinned revision of Mistral-Small-3.2-24B
REVISIONS = "configs/model_revisions.yaml"
OUT_DIR = "build/panel_open_weight"
RESULTS = "results/final/panel_open_weight_check"  # .json and .md
DECODING = {"temperature": 0.0, "top_p": 1.0, "seed": 0, "max_tokens_per_answer_line": 100, "max_tokens_extra": 400,
            "completion_batch_size": 16, "prefill_batch_size": 4, "prefill_step_size": 2048, "prefix_cache": False,
            "retries": 1, "job_order": "most statements first, then packet order, then panel judge order"}
BOOTSTRAP = {"n": 2000, "seed": 2026, "unit": "note", "interval": "percentile 2.5-97.5"}

LAUNCH = ("You are the {title} judge (judge id `{judge}`) of the ConsultTrace AI judge panel; this is round 0 "
          "(independent labelling). Your instructions are the system prompt above ({prompt}); follow them exactly. In "
          "this session you have no files and no tools: your packet is in this message (packet {packet}, sent one note "
          "at a time) and your reply is your output file. Reply with exactly one JSON line per statement id of the "
          "packet, in packet order, and nothing else: no code fences, no comments, no final message. The validator is "
          "run on your reply, and you will be told about any problem.")
REMINDER = ("Now write your output: {n} JSON lines, one per statement id from {first} to {last}, in packet order, and "
            "nothing else.")
RETRY = ("The validator reported problems with your output:\n\n{report}\n\nWrite your answers to exactly the {k} "
         "statement ids listed after RERUN, one JSON line each in the same format, and nothing else. Your other answers "
         "are kept.")

NOTE_HEAD = re.compile(r"^## Note (\d+) of (\d+) · (\S+) · (\d+) statements$")
STATEMENT = re.compile(r"^- \[([^\]]+)\] (.*)$")
SECTION = re.compile(r"^\*\*(.*)\*\*$")
NO_SECTION = "(no section heading)"
FENCE = re.compile(r"^\s*```")


# ----------------------------------------------------------------------------------------------------------------
# inputs: the real_dev round-0 packets, one note at a time, and the judge prompts
# ----------------------------------------------------------------------------------------------------------------
@dataclass(frozen=True)
class NoteTask:
    batch: int
    position: int  # 1-based place of the note in its packet
    note_id: str
    ids: tuple[str, ...]
    packet: str  # the one-note packet sent to the model

    @property
    def name(self) -> str:
        return f"{batch_name(self.batch)}/{self.position}:{self.note_id}"


def parse_packet(text: str) -> list[tuple[str, list[dict]]]:
    """[(note id, label-free statements)] of a round-0 packet; each note must re-render to its lines in the packet."""
    notes: list[tuple[str, int, list[str]]] = []
    current = None
    for line in text.split("\n"):
        m = NOTE_HEAD.match(line)
        if m:
            current = (m.group(3), int(m.group(4)), [])
            notes.append(current)
        elif line.startswith("— end of packet"):
            current = None
        elif current is not None:
            current[2].append(line)
    out = []
    for nid, n_stated, body in notes:
        while body and not body[0]:
            body.pop(0)
        while body and not body[-1]:
            body.pop()
        stmts, section = [], ""
        for line in body:
            m = STATEMENT.match(line)
            if m:
                sid, rest = m.groups()
                item = rest.startswith("• ")
                stmts.append({"statement_id": sid, "note_id": nid, "idx": int(sid.rpartition("#")[2]),
                              "section": section, "text": rest[2:] if item else rest, "is_list_item": item})
            elif SECTION.match(line):
                section = SECTION.match(line).group(1)
                section = "" if section == NO_SECTION else section
            elif line:
                raise PanelError(f"note {nid}: a packet line is neither a section heading nor a statement")
        if len(stmts) != n_stated or render_note(stmts) != body:
            raise PanelError(f"note {nid}: the statements read back from the packet do not reproduce it")
        out.append((nid, stmts))
    return out


def load_tasks(phase: Phase) -> tuple[dict, list[NoteTask]]:
    """The round-0 key and one task per note of the real_dev packets (packet order), each checked against the key."""
    if phase.name != "dev":
        raise PanelError("the open-weight check runs on the real_dev packets only (phase dev)")
    key = read_key(phase)
    tasks = []
    for b in key["batches"]:
        data = (phase.root / b["packet"]).read_bytes()
        if sha256_bytes(data) != b["packet_sha256"]:
            raise PanelError(f"{b['packet']} differs from the packet recorded in {phase.rel(phase.key_file)}")
        notes = parse_packet(data.decode("utf-8"))
        if [nid for nid, _ in notes] != b["note_ids"] or \
                [s["statement_id"] for _, st in notes for s in st] != b["statement_ids"]:
            raise PanelError(f"{b['packet']}: notes or statement ids differ from the key")
        for pos, (nid, stmts) in enumerate(notes, 1):
            if note_digest(stmts) != key["note_sha256"][nid]:
                raise PanelError(f"{b['packet']}: note {nid} differs from the statements recorded in the key")
            tasks.append(NoteTask(b["batch"], pos, nid, tuple(s["statement_id"] for s in stmts),
                                  render_packet(b["batch"], len(key["batches"]), [(nid, stmts)])))
    return key, tasks


def load_prompts(root: Path, key: dict) -> dict[str, str]:
    """judge -> prompts/panel/judge_<judge>.md, which must be the file the Claude judges used in round 0."""
    out = {}
    for j in JUDGES:
        rel = judge_prompt(j)
        if sha256_file(root / rel) != key["prompts"].get(rel):
            raise PanelError(f"{rel} differs from the prompt recorded in the round-0 key")
        out[j] = (root / rel).read_text(encoding="utf-8")
    return out


def model_spec(root: Path) -> dict:
    import yaml

    cfg = yaml.safe_load((root / STAGE2_CONFIG).read_text(encoding="utf-8"))["llm_judge"]
    pinned = yaml.safe_load((root / REVISIONS).read_text(encoding="utf-8")).get(cfg["repo"])
    if pinned != cfg["revision"]:
        raise PanelError(f"{cfg['repo']}: revision in {STAGE2_CONFIG} differs from {REVISIONS}")
    return {"key": cfg["model_key"], "repo": cfg["repo"], "revision": cfg["revision"],
            "id": f"{cfg['repo']}@{cfg['revision']}",
            "family": "Mistral (Mistral AI), dense 24B, instruction-tuned, 4-bit MLX quantization (group size 64)"}


# ----------------------------------------------------------------------------------------------------------------
# messages and the parsing of a reply
# ----------------------------------------------------------------------------------------------------------------
def first_messages(judge: str, system: str, task: NoteTask) -> list[dict]:
    user = (LAUNCH.format(title=ROLE_TITLES[judge], judge=judge, prompt=judge_prompt(judge), packet=batch_name(task.batch))
            + "\n\n" + task.packet + "\n" + REMINDER.format(n=len(task.ids), first=task.ids[0], last=task.ids[-1]))
    return [{"role": "system", "content": system}, {"role": "user", "content": user}]


def retry_messages(first: list[dict], reply: str, rep: Report) -> list[dict]:
    report = "\n".join(line for line in rep.lines(verbose=True) if not line.startswith("  WARNING"))
    return first + [{"role": "assistant", "content": reply},
                    {"role": "user", "content": RETRY.format(report=report, k=len(rep.rerun))}]


def reply_lines(text: str) -> list[str]:
    """A reply as candidate JSONL lines for the panel validator. Mechanical only: code fences and lines that do not
    start with '{' are blanked (line numbers are kept), a trailing comma is dropped, a JSON array is split into lines."""
    lines = text.split("\n")
    body = "\n".join(line for line in lines if not FENCE.match(line)).strip()
    if body.startswith("["):
        try:
            arr = json.loads(body)
        except ValueError:
            arr = None
        if isinstance(arr, list) and arr and all(isinstance(x, dict) for x in arr):
            return [json.dumps(x, ensure_ascii=False) for x in arr]
    out = []
    for line in lines:
        s = line.strip()
        out.append((s[:-1] if s.endswith(",") else s) if s.startswith("{") else "")
    return out


def check_reply(text: str, expected: list[str] | tuple[str, ...], name: str = "output") -> Report:
    return validate_lines(reply_lines(text), list(expected), 0, None, name)


def merge_retry(first: Report, retry_text: str | None) -> tuple[dict[str, dict], list[str]]:
    """(valid answers: those of the first reply plus the retry's answers to the first reply's RERUN ids only,
    ids still without a valid answer)."""
    answers = dict(first.valid)
    todo = first.rerun
    if todo and retry_text is not None:
        fix = check_reply(retry_text, todo, "retry")
        answers.update({sid: fix.valid[sid] for sid in todo if sid in fix.valid})
    return answers, [sid for sid in first.expected if sid not in answers]


def vote(rec: dict) -> tuple[str, str | None]:
    return rec["label"], rec["subtype"] if rec["label"] == "CRITICAL" else None


# ----------------------------------------------------------------------------------------------------------------
# generation (MLX)
# ----------------------------------------------------------------------------------------------------------------
def job_key(model_id: str, messages: list[dict]) -> str:
    return sha256_bytes(json.dumps({"model": model_id, "decoding": DECODING, "messages": messages},
                                   sort_keys=True, ensure_ascii=False).encode("utf-8"))


def max_tokens(n_lines: int) -> int:
    return DECODING["max_tokens_per_answer_line"] * n_lines + DECODING["max_tokens_extra"]


class Engine:
    """The model loaded by consulttrace.gen.llm.LocalLLM; greedy decoding with mlx_lm's continuous-batching
    BatchGenerator (as batch_generate, keeping each sequence's finish reason)."""

    def __init__(self, model_path: str):
        from consulttrace.gen.llm import LocalLLM

        self.path = model_path
        self.llm = LocalLLM(model_path)
        self.tokenizer = self.llm.tokenizer
        self._fixed = None

    def render(self, messages: list[dict]) -> str:
        return self.tokenizer.apply_chat_template(messages, add_generation_prompt=True, tokenize=False)

    def encode(self, messages: list[dict]) -> list[int]:
        return list(self.tokenizer.encode(self.render(messages), add_special_tokens=False))

    def regex_check(self, texts: list[str], ids: list[list[int]]) -> int | None:
        """Prompts tokenized differently with transformers' fix_mistral_regex=True (None: the flag is unavailable)."""
        try:
            from transformers import AutoTokenizer

            if self._fixed is None:
                self._fixed = AutoTokenizer.from_pretrained(self.path, fix_mistral_regex=True)
            return sum(list(self._fixed.encode(t, add_special_tokens=False)) != i for t, i in zip(texts, ids))
        except Exception:  # noqa: BLE001 - a provenance check only
            return None

    def run(self, jobs: list[dict], on_done, log=print) -> dict:
        import mlx.core as mx
        from mlx_lm.generate import BatchGenerator
        from mlx_lm.sample_utils import make_sampler

        mx.random.seed(DECODING["seed"])
        texts = [self.render(j["messages"]) for j in jobs]
        prompts = [list(self.tokenizer.encode(t, add_special_tokens=False)) for t in texts]
        regex_diff = self.regex_check(texts, prompts)
        gen = BatchGenerator(self.llm.model, stop_tokens=[[t] for t in self.tokenizer.eos_token_ids],
                             sampler=make_sampler(temp=DECODING["temperature"], top_p=DECODING["top_p"]),
                             completion_batch_size=DECODING["completion_batch_size"],
                             prefill_batch_size=DECODING["prefill_batch_size"],
                             prefill_step_size=DECODING["prefill_step_size"])
        t0, started = time.time(), now()
        uids = gen.insert(prompts, [j["max_tokens"] for j in jobs])
        index = dict(zip(uids, range(len(jobs))))
        tokens: dict[int, list[int]] = {u: [] for u in uids}
        done = 0
        try:
            with gen.stats() as st:
                while responses := gen.next_generated():
                    for r in responses:
                        if r.finish_reason != "stop":
                            tokens[r.uid].append(int(r.token))
                        if r.finish_reason is None:
                            continue
                        i, out = index[r.uid], tokens.pop(r.uid)
                        on_done(jobs[i], self.tokenizer.decode(out), r.finish_reason, len(prompts[i]), len(out))
                        done += 1
                        if done % 5 == 0 or done == len(jobs):
                            log(f"[{time.strftime('%H:%M:%S')}] {done}/{len(jobs)} replies, {time.time() - t0:.0f}s")
        finally:
            gen.close()
            mx.clear_cache()
        return {"started": started, "finished": now(), "jobs": len(jobs), "wall_seconds": round(time.time() - t0, 1),
                "prompt_tokens": st.prompt_tokens, "generation_tokens": st.generation_tokens,
                "prompt_seconds": round(st.prompt_time, 1), "decode_seconds": round(st.decode_time, 1),
                "generation_tokens_per_second": round(st.generation_tps, 1), "peak_memory_gb": round(st.peak_memory, 1),
                "prompts_tokenized_differently_with_fix_mistral_regex": regex_diff}


def load_cache(path: Path) -> dict[str, dict]:
    out = {}
    if path.exists():
        for line in path.read_text(encoding="utf-8").splitlines():
            try:
                rec = json.loads(line)
            except ValueError:
                continue  # a line cut by an interrupted write: that reply is generated again
            out[rec["key"]] = rec
    return out


def generate_pass(n: int, jobs: list[dict], cache: dict, out: Path, spec: dict, state: dict, allow: bool,
                  log=print) -> None:
    todo = [j for j in jobs if j["key"] not in cache]
    log(f"pass {n}: {len(jobs)} calls, {len(jobs) - len(todo)} cached, {len(todo)} to generate")
    if not todo:
        return
    if not allow:
        raise PanelError(f"pass {n}: {len(todo)} replies are not in {out / 'responses.jsonl'} (run without --no-generate)")
    if state.get("engine") is None:
        from consulttrace.stage2.llm_judge import resolve_model_path

        t0 = time.time()
        state["engine"] = Engine(resolve_model_path({"repo": spec["repo"], "revision": spec["revision"]}))
        state["load_seconds"] = round(time.time() - t0, 1)
        log(f"loaded {spec['id']} in {state['load_seconds']}s (MLX cache cap {state['engine'].llm.cache_limit_gb} GiB)")
    out.mkdir(parents=True, exist_ok=True)
    fh = open(out / "responses.jsonl", "a", encoding="utf-8")

    def on_done(job: dict, text: str, finish: str, n_in: int, n_out: int) -> None:
        rec = {"key": job["key"], "pass": n, "judge": job["judge"], "batch": job["batch"], "note_id": job["note_id"],
               "n_expected": job["n_expected"], "max_tokens": job["max_tokens"], "n_prompt_tokens": n_in,
               "n_output_tokens": n_out, "finish_reason": finish, "response": text, "time": now()}
        cache[job["key"]] = rec
        fh.write(json.dumps(rec, ensure_ascii=False) + "\n")
        fh.flush()

    try:
        stats = state["engine"].run(todo, on_done, log)
    finally:
        fh.close()
    stats.update({"pass": n, "model": spec["id"], "load_seconds": state.pop("load_seconds", 0.0)})
    with open(out / "run_log.jsonl", "a", encoding="utf-8") as lf:
        lf.write(json.dumps(stats) + "\n")
    log(f"pass {n}: {stats['generation_tokens']:,} tokens generated in {stats['wall_seconds']}s "
        f"({stats['generation_tokens_per_second']} tok/s decoding), peak memory {stats['peak_memory_gb']} GB")


def order_jobs(jobs: list[dict]) -> list[dict]:
    return sorted(jobs, key=lambda j: (-j["n_expected"], j["task_index"], JUDGES.index(j["judge"])))


# ----------------------------------------------------------------------------------------------------------------
# the open-weight panel: round-0 rule and comparisons
# ----------------------------------------------------------------------------------------------------------------
def panel_round0(votes: dict[str, dict[str, tuple]], order: list[str]) -> tuple[dict[str, Decision], dict[str, list]]:
    """The panel's round-0 majority (common.decide) of every statement with all five votes; the others are returned
    with the judges that did not answer them (no label is imputed)."""
    decisions, lacking = {}, {}
    for sid in order:
        miss = [j for j in JUDGES if sid not in votes[j]]
        if miss:
            lacking[sid] = miss
        else:
            decisions[sid] = decide([votes[j][sid] for j in JUDGES])
    return decisions, lacking


def headline(c: dict) -> dict:
    k = c["critical"]
    return {"kappa_binary": c["kappa_binary"], "kappa_6way": c["kappa_6way"], "accuracy_binary": c["accuracy_binary"],
            "accuracy_6way": c["accuracy_6way"], "critical_precision": k["precision"], "critical_recall": k["recall"],
            "critical_f1": k["f1"]}


def quantile(xs: list[float], q: float) -> float:
    xs = sorted(xs)
    pos = q * (len(xs) - 1)
    lo = int(pos)
    hi = min(lo + 1, len(xs) - 1)
    return xs[lo] + (xs[hi] - xs[lo]) * (pos - lo)


def bootstrap(ids: list[str], note_of: dict[str, str], ref: dict, pred: dict, n: int = BOOTSTRAP["n"],
              seed: int = BOOTSTRAP["seed"]) -> dict:
    """Percentile intervals of the headline metrics of `pred` vs `ref`, resampling notes with replacement."""
    notes = sorted({note_of[s] for s in ids})
    groups = {nt: [s for s in ids if note_of[s] == nt] for nt in notes}
    rng = random.Random(seed)
    draws = collections.defaultdict(list)
    for _ in range(n):
        sample = [s for nt in (rng.choice(notes) for _ in notes) for s in groups[nt]]
        for k, v in headline(pst.compare(ref, pred, sample)).items():
            if v is not None:
                draws[k].append(v)
    return {k: {"lo": quantile(v, 0.025), "hi": quantile(v, 0.975), "defined_in": len(v)} for k, v in draws.items()}


def round0_agreement(votes: dict[str, dict[str, tuple]], ids: list[str]) -> dict:
    """Fleiss' kappa (6-way; binary), unanimity and mean pairwise Cohen's kappa of five judges on `ids`."""
    items6 = [[votes[j][s][0] for j in JUDGES] for s in ids]
    items2 = [[pst.binary(x) for x in it] for it in items6]
    unan6, unan2 = sum(len(set(it)) == 1 for it in items6), sum(len(set(it)) == 1 for it in items2)
    pairs = []
    for a, b in itertools.combinations(JUDGES, 2):
        la, lb = [votes[a][s][0] for s in ids], [votes[b][s][0] for s in ids]
        pairs.append({"a": a, "b": b, "kappa_6way": pst.cohen_kappa(la, lb),
                      "kappa_binary": pst.cohen_kappa([pst.binary(x) for x in la], [pst.binary(x) for x in lb])})
    mean = lambda k: pst._ratio(sum(p[k] for p in pairs if p[k] is not None),  # noqa: E731
                                sum(p[k] is not None for p in pairs))
    return {"n": len(ids), "fleiss_kappa_6way": pst.fleiss_kappa(items6), "fleiss_kappa_binary": pst.fleiss_kappa(items2),
            "unanimous_6way": {"n": unan6, "rate": pst._ratio(unan6, len(ids))},
            "unanimous_binary": {"n": unan2, "rate": pst._ratio(unan2, len(ids))},
            "mean_pairwise_kappa_6way": mean("kappa_6way"), "mean_pairwise_kappa_binary": mean("kappa_binary"),
            "pairs": pairs}


def label_counts(labels: dict[str, tuple], ids: list[str]) -> dict[str, int]:
    return {lab: sum(labels[s][0] == lab for s in ids) for lab in LABELS}


def load_claude(phase: Phase, order: list[str]) -> tuple[dict, dict, dict, dict]:
    """The frozen Claude-panel labels of real_dev (final, round-0 majority, round-0 votes per judge) and the SHA-256
    of the three files, which must match final/manifest.json."""
    fd = phase.final_dir
    files = {"labels": fd / "labels.jsonl", "labels_r0maj": fd / "labels_r0maj.jsonl", "votes": fd / "votes.jsonl"}
    recorded = read_json(fd / "manifest.json")["outputs"]
    sums = {phase.rel(p): sha256_file(p) for p in files.values()}
    if any(recorded.get(p) != h for p, h in sums.items()):
        raise PanelError(f"the Claude-panel label files differ from {phase.rel(fd / 'manifest.json')}")
    final = {r["statement_id"]: (r["label"], r["subtype"]) for r in read_jsonl(files["labels"])}
    r0maj = {r["statement_id"]: (r["label"], r["subtype"]) for r in read_jsonl(files["labels_r0maj"])}
    r0 = {j: {} for j in JUDGES}
    for v in read_jsonl(files["votes"]):
        if v["round"] == 0:
            r0[v["judge"]][v["statement_id"]] = (v["label"], v["subtype"])
    if set(final) != set(order) or set(r0maj) != set(order) or any(set(r0[j]) != set(order) for j in JUDGES):
        raise PanelError("the Claude-panel label files do not cover exactly the real_dev statements of the key")
    return final, r0maj, r0, sums


def summarize(phase: Phase, key: dict, tasks: list[NoteTask], answers: dict[str, dict[str, dict]],
              calls: dict, files: dict, spec: dict, run_log: list[dict], inputs: dict) -> tuple[dict, list[dict]]:
    """The text-free summary (results JSON) and the open-weight panel's label rows."""
    order = [s for t in tasks for s in t.ids]
    if order != key_statement_ids(key):
        raise PanelError("the tasks do not cover the statements of the round-0 key in order")
    note_of = {s: t.note_id for t in tasks for s in t.ids}
    votes = {j: {sid: vote(rec) for sid, rec in answers[j].items()} for j in JUDGES}
    decisions, lacking = panel_round0(votes, order)
    final, r0maj, claude_r0, claude_sums = load_claude(phase, order)
    _, silver = pst.load_reference(phase, set(order))  # silver labels of exactly these real_dev ids
    ids = [s for s in order if s in decisions]
    ow = {s: (d.label, d.subtype) for s, d in decisions.items()}

    rows = []
    for sid in order:
        if sid in decisions:
            d = decisions[sid]
            rows.append({"statement_id": sid, "label": d.label, "subtype": d.subtype,
                         "source": f"open_weight_r0maj:{d.kind}", "votes_r0": {j: show(*votes[j][sid]) for j in JUDGES},
                         "unanimous_r0": d.kind == "unanimous"})
        else:
            rows.append({"statement_id": sid, "label": None, "subtype": None, "source": "open_weight_r0maj:unanswered",
                         "votes_r0": {j: show(*votes[j][sid]) if sid in votes[j] else None for j in JUDGES},
                         "unanswered_by": lacking[sid]})

    per_judge = {}
    for j in JUDGES:
        cs = [c for c in calls.values() if c["judge"] == j]
        per_judge[j] = {"answered": len(answers[j]), "unanswered": len(order) - len(answers[j]),
                        "calls": len(cs), "retried_calls": sum(c["retried"] for c in cs),
                        "first_reply": {k: sum(c["first"][k] for c in cs) for k in
                                        ("valid", "missing", "invalid", "duplicate", "unknown", "unreadable_lines",
                                         "reason_warnings")},
                        "first_replies_cut_at_max_tokens": sum(c["first_finish"] == "length" for c in cs),
                        "recovered_by_retry": sum(c["recovered"] for c in cs),
                        "label_counts": {lab: sum(v[0] == lab for v in votes[j].values()) for lab in LABELS},
                        "confidence_counts": dict(sorted(collections.Counter(
                            r["confidence"] for r in answers[j].values()).items()))}
    kinds = collections.Counter(d.kind for d in decisions.values())

    claude_ids_r0 = round0_agreement(claude_r0, ids)
    mistral_r0 = round0_agreement(votes, ids)
    per_role = {}
    for j in JUDGES:
        aj = [s for s in order if s in votes[j]]
        per_role[j] = {"n": len(aj), "vs_claude_final": pst.compare(final, votes[j], aj),
                       "vs_claude_same_role_r0": pst.compare(claude_r0[j], votes[j], aj),
                       "vs_silver": pst.compare(silver, votes[j], aj),
                       "claude_same_role_r0_vs_claude_final": pst.compare(final, claude_r0[j], aj)}
    vs_final = pst.compare(final, ow, ids)
    vs_silver = {"open_weight_panel": pst.compare(silver, ow, ids), "claude_final": pst.compare(silver, final, ids),
                 "claude_r0maj": pst.compare(silver, r0maj, ids)}
    k = vs_final["critical"]
    summary = {
        "what": "ConsultTrace AI judge panel: open-weight check of round 0 (Mistral-Small-3.2-24B) on real_dev vs the "
                "frozen Claude-panel labels (text-free)",
        "scope": SCOPE, "registration": REGISTRATION, "version": VERSION, "created_at": now(),
        "date": datetime.now().astimezone().date().isoformat(),
        "model": {**spec, "loader": "consulttrace.gen.llm.LocalLLM (mlx_lm.load); path from "
                                    "consulttrace.stage2.llm_judge.resolve_model_path (offline, pinned snapshot)"},
        "decoding": DECODING,
        "procedure": {
            "same_as_panel_round0": ["judge prompts prompts/panel/judge_<role>.md verbatim (system message; SHA-256 = "
                                     "round-0 key)", "the real_dev round-0 packets (SHA-256 = packets/key.json; each "
                                     "note re-checked against the key's note SHA-256)",
                                     "answer format and panel validator (consulttrace.panel.validate)",
                                     "round-0 decision rule consulttrace.panel.common.decide (no deliberation)"],
            "differences": ["chat model without tools: the launch message is adapted (templates in 'Messages'); the judge "
                            "cannot open files or run the validator itself",
                            "one note per call (a five-note packet needs one 264-353-line answer, ~15-20k output tokens, "
                            "in a single greedy pass): one-note packets rendered by consulttrace.panel.packets."
                            "render_packet with the packet's batch number",
                            "one retry with the validator's report for missing / invalid / duplicate ids; ids still "
                            "missing are unanswered (never imputed); statements without five answers get no "
                            "open-weight panel label and are left out of every comparison",
                            "4-bit quantized open-weight model, greedy decoding, continuous batching (outputs can "
                            "depend on the batch composition; the job order is fixed)"],
            "launch_template": LAUNCH, "reminder_template": REMINDER, "retry_template": RETRY,
            "pilot": "before the run, a one-note technical pilot (the first note of packet b01, five calls; outputs in "
                     "build/panel_open_weight/pilot/, not used) checked the reply format: all 125 answers were valid "
                     "and nothing (prompt, messages, parsing or decoding) was changed after it",
            "claude_panel": "GitHub Copilot sub-agents running claude-opus-5.5: five judges, round 0 blind, then up to "
                            "three deliberation rounds (docs/panel_protocol.md); labels frozen 2026-12-17"},
        "inputs": {**inputs, **claude_sums, phase.rel(phase.path("silver")): sha256_file(phase.path("silver"))},
        "runtime": runtime(run_log),
        "completeness": {"notes": len(tasks), "statements": len(order), "calls": len(calls),
                         "retried_calls": sum(c["retried"] for c in calls.values()),
                         "judge_answers_expected": len(order) * len(JUDGES),
                         "judge_answers_unanswered": sum(len(order) - len(answers[j]) for j in JUDGES),
                         "per_judge": per_judge, "answer_files": files,
                         "statements_with_open_weight_label": len(ids),
                         "statements_without_open_weight_label": len(lacking),
                         "statements_without_label_ids": sorted(lacking, key=order.index)},
        "panel_rule": {"by_kind": {kd: kinds.get(kd, 0) for kd in ("unanimous", "majority", "majority_tiebreak")},
                       "precedence_used": sum(d.precedence_used for d in decisions.values())},
        "round0_agreement": {"open_weight": mistral_r0, "claude_same_statements": claude_ids_r0},
        "vs_claude_final": {**vs_final, "binary_confusion": {"rows": "Claude final", "cols": "open-weight panel",
                                                             "labels": ["CRITICAL", "NOT"],
                                                             "matrix": [[k["tp"], k["fn"]],
                                                                        [k["fp"], vs_final["n"] - k["tp"] - k["fn"] - k["fp"]]]},
                            "bootstrap_95": bootstrap(ids, note_of, final, ow)},
        "vs_claude_r0maj": pst.compare(r0maj, ow, ids),
        "per_role": per_role,
        "silver": {**vs_silver, "bootstrap_95": {"open_weight_panel": bootstrap(ids, note_of, silver, ow),
                                                 "claude_final": bootstrap(ids, note_of, silver, final)}},
        "label_counts": {"open_weight_panel": label_counts(ow, ids), "claude_final": label_counts(final, ids),
                         "claude_r0maj": label_counts(r0maj, ids), "silver": label_counts(silver, ids)},
        "bootstrap": BOOTSTRAP,
    }
    return summary, rows


def runtime(run_log: list[dict]) -> dict:
    import importlib.metadata as md

    env = {"python": platform.python_version(), "machine": platform.machine()}
    for pkg in ("mlx", "mlx-lm", "transformers"):
        try:
            env[pkg] = md.version(pkg)
        except md.PackageNotFoundError:
            env[pkg] = None
    try:
        import mlx.core as mx

        info = mx.device_info() if hasattr(mx, "device_info") else mx.metal.device_info()
        env["device"] = f"{info.get('device_name')}, {info.get('memory_size', 0) / 2 ** 30:.0f} GiB"
    except Exception:  # noqa: BLE001 - provenance only
        env["device"] = None
    total = sum(r["wall_seconds"] + r.get("load_seconds", 0.0) for r in run_log)
    return {"total_seconds": round(total, 1), "total_minutes": round(total / 60, 1), "passes": run_log,
            "generation_tokens": sum(r["generation_tokens"] for r in run_log),
            "prompt_tokens": sum(r["prompt_tokens"] for r in run_log), "environment": env}


# ----------------------------------------------------------------------------------------------------------------
# run
# ----------------------------------------------------------------------------------------------------------------
def run(root: Path = ROOT, out: Path | None = None, pilot: int | None = None, allow_generate: bool = True,
        log=print) -> dict | None:
    root = Path(root).resolve()
    out = Path(out) if out else root / OUT_DIR / ("pilot" if pilot else "")
    phase = Phase("dev", root)
    key, tasks = load_tasks(phase)
    if pilot:
        tasks = tasks[:pilot]
    systems = load_prompts(root, key)
    spec = model_spec(root)
    inputs = {phase.rel(phase.key_file): sha256_file(phase.key_file),
              **{b["packet"]: b["packet_sha256"] for b in key["batches"]},
              **{judge_prompt(j): key["prompts"][judge_prompt(j)] for j in JUDGES}}
    cache = load_cache(out / "responses.jsonl")
    state: dict = {}

    first = {}
    for ti, t in enumerate(tasks):
        for j in JUDGES:
            msgs = first_messages(j, systems[j], t)
            first[(j, ti)] = {"key": job_key(spec["id"], msgs), "messages": msgs, "judge": j, "batch": t.batch,
                              "note_id": t.note_id, "task_index": ti, "n_expected": len(t.ids),
                              "max_tokens": max_tokens(len(t.ids))}
    generate_pass(1, order_jobs(list(first.values())), cache, out, spec, state, allow_generate, log)

    reports, retries = {}, {}
    for (j, ti), job in first.items():
        rep = check_reply(cache[job["key"]]["response"], tasks[ti].ids)
        reports[(j, ti)] = rep
        if rep.rerun:
            msgs = retry_messages(job["messages"], cache[job["key"]]["response"], rep)
            retries[(j, ti)] = {"key": job_key(spec["id"], msgs), "messages": msgs, "judge": j, "batch": job["batch"],
                                "note_id": job["note_id"], "task_index": ti, "n_expected": len(rep.rerun),
                                "max_tokens": max_tokens(len(rep.rerun))}
    generate_pass(2, order_jobs(list(retries.values())), cache, out, spec, state, allow_generate, log)

    answers: dict[str, dict[str, dict]] = {j: {} for j in JUDGES}
    calls = {}
    for (j, ti), rep in reports.items():
        retry = retries.get((j, ti))
        got, still = merge_retry(rep, cache[retry["key"]]["response"] if retry else None)
        answers[j].update(got)
        calls[f"{j}/{tasks[ti].name}"] = {
            "judge": j, "first_finish": cache[first[(j, ti)]["key"]]["finish_reason"], "retried": retry is not None,
            "recovered": len(rep.rerun) - len(still),
            "first": {"valid": len(rep.valid), "missing": len(rep.missing), "invalid": len(rep.invalid),
                      "duplicate": len(rep.duplicates), "unknown": len(rep.unknown),
                      "unreadable_lines": len(rep.parse_errors), "reason_warnings": len(rep.warnings)}}

    files = {}
    for b in key["batches"]:
        ids = [s for s in b["statement_ids"] if any(s in t.ids for t in tasks)]
        if not ids:
            continue
        for j in JUDGES:
            path = out / "round0" / j / f"batch_{b['batch']:02d}.jsonl"
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_bytes(jsonl_bytes(answers[j][s] for s in ids if s in answers[j]))
            rep = validate_file(path, ids, 0)  # the panel validator on the assembled answer file
            files[f"{j}/batch_{b['batch']:02d}"] = {"expected": len(ids), "valid": len(rep.valid),
                                                     "unanswered": len(rep.missing), "ok": rep.ok}
    if pilot:
        for name, c in calls.items():
            log(f"  {name}: first reply {c['first']}, finish {c['first_finish']}, retried {c['retried']}, "
                f"recovered {c['recovered']}")
        log(f"pilot: {sum(len(a) for a in answers.values())} of {sum(len(t.ids) for t in tasks) * len(JUDGES)} answers "
            f"valid; files in {out}")
        return None
    run_log = [json.loads(line) for line in (out / "run_log.jsonl").read_text(encoding="utf-8").splitlines()] \
        if (out / "run_log.jsonl").exists() else []
    summary, rows = summarize(phase, key, tasks, answers, calls, files, spec, run_log, inputs)
    (out / "labels.jsonl").write_bytes(jsonl_bytes(rows))
    res = root / RESULTS
    res.parent.mkdir(parents=True, exist_ok=True)
    res.with_suffix(".json").write_bytes(json_bytes(summary))
    res.with_suffix(".md").write_text(render_md(summary), encoding="utf-8")
    return summary


# ----------------------------------------------------------------------------------------------------------------
# markdown
# ----------------------------------------------------------------------------------------------------------------
def _ci(b: dict, k: str, fmt=pst.f3) -> str:
    return f"[{fmt(b[k]['lo'])}, {fmt(b[k]['hi'])}]" if k in b else "–"


def render_md(s: dict) -> str:
    f3, pct, table = pst.f3, pst.pct, pst._table
    comp, rt, vf, bs = s["completeness"], s["runtime"], s["vs_claude_final"], s["vs_claude_final"]["bootstrap_95"]
    m0, c0 = s["round0_agreement"]["open_weight"], s["round0_agreement"]["claude_same_statements"]
    L = ["# AI judge panel — open-weight check of round 0 (Mistral-Small-3.2-24B), real_dev", "",
         f"**{s['scope'][0].upper() + s['scope'][1:]}.** Registered as optional ({s['registration']}); run on "
         f"{s['date']} after the panel labels were frozen. Text-free: counts, labels and statement ids only. Built by "
         "`python -m consulttrace.panel.open_weight_check`; raw replies in `build/panel_open_weight/` (git-ignored).", "",
         "## What was run", "",
         f"* Model: `{s['model']['repo']}` at revision `{s['model']['revision']}` ({s['model']['family']}), the Stage-2 "
         "LLM judge; loaded by `consulttrace.gen.llm.LocalLLM` on "
         f"{rt['environment'].get('device')} (MLX {rt['environment'].get('mlx')}, mlx-lm {rt['environment'].get('mlx-lm')}).",
         f"* Decoding: greedy (temperature {s['decoding']['temperature']}), seed {s['decoding']['seed']}, max tokens "
         f"{s['decoding']['max_tokens_per_answer_line']} per expected answer line + {s['decoding']['max_tokens_extra']}, "
         f"continuous batching (up to {s['decoding']['completion_batch_size']} sequences, prefill "
         f"{s['decoding']['prefill_batch_size']}), no prefix cache; {s['decoding']['retries']} retry per call.",
         "* Same as the Claude panel's round 0: the five judge prompts `prompts/panel/judge_<role>.md` (verbatim, system "
         "message), the real_dev round-0 packets, the answer format and validator, the round-0 decision rule "
         "(`consulttrace.panel.common.decide`). No deliberation.",
         "* Differences:"] + [f"  * {d}" for d in s["procedure"]["differences"]] + [
         f"* Pilot: {s['procedure']['pilot']}.",
         f"* Runtime: **{rt['total_minutes']} min** ({rt['total_seconds']} s, model load included) for "
         f"{comp['calls']} calls and {comp['retried_calls']} retry call{'' if comp['retried_calls'] == 1 else 's'}; "
         f"{rt['prompt_tokens']:,} prompt tokens, {rt['generation_tokens']:,} generated tokens.", "",
         "## Completeness", "",
         f"{comp['statements']:,} statements of {comp['notes']} notes × 5 judges = {comp['judge_answers_expected']:,} "
         f"answers expected; **{comp['judge_answers_unanswered']} unanswered** after the retry. "
         f"{comp['statements_with_open_weight_label']:,} statements have all five answers and an open-weight panel "
         f"label; {comp['statements_without_open_weight_label']} have none and are left out of every comparison.", ""]
    L += table(["judge", "answered", "unanswered", "first reply: missing / invalid / duplicate / unknown / unreadable",
                "replies cut at max tokens", "retried calls", "recovered by retry", "reason > 20 words (warnings)"],
               [[j, v["answered"], v["unanswered"],
                 " / ".join(str(v["first_reply"][k]) for k in ("missing", "invalid", "duplicate", "unknown",
                                                               "unreadable_lines")),
                 v["first_replies_cut_at_max_tokens"], v["retried_calls"], v["recovered_by_retry"],
                 v["first_reply"]["reason_warnings"]] for j, v in comp["per_judge"].items()])
    pr = s["panel_rule"]
    L += ["", f"Round-0 rule on the open-weight votes: unanimous {pr['by_kind']['unanimous']}, majority "
          f"{pr['by_kind']['majority']}, majority with tie-break {pr['by_kind']['majority_tiebreak']} (precedence used "
          f"{pr['precedence_used']}).", "",
          "## Open-weight panel vs the Claude panel (frozen final labels)", "",
          f"Reference = the Claude panel's final real_dev labels (CRITICAL precision and recall take them as the truth); "
          f"n = {vf['n']:,}. 95% intervals: note-level bootstrap ({s['bootstrap']['n']} resamples of the 20 notes).", ""]
    k = vf["critical"]
    L += table(["metric", "value", "95% interval"],
               [["agreement, 6-way", pct(vf["accuracy_6way"]), _ci(bs, "accuracy_6way", pct)],
                ["Cohen's κ, 6-way", f3(vf["kappa_6way"]), _ci(bs, "kappa_6way")],
                ["agreement, binary (CRITICAL vs not)", pct(vf["accuracy_binary"]), _ci(bs, "accuracy_binary", pct)],
                ["Cohen's κ, binary", f3(vf["kappa_binary"]), _ci(bs, "kappa_binary")],
                ["CRITICAL precision", f3(k["precision"]), _ci(bs, "critical_precision")],
                ["CRITICAL recall", f3(k["recall"]), _ci(bs, "critical_recall")],
                ["CRITICAL F1", f3(k["f1"]), _ci(bs, "critical_f1")],
                ["CRITICAL: Claude / open-weight / both", f"{k['reference_critical']} / {k['panel_critical']} / {k['tp']}",
                 ""],
                ["subtype agreement where both say CRITICAL",
                 f"{vf['subtype_agreement_both_critical']['same']} of {vf['subtype_agreement_both_critical']['n']}", ""]])
    L += ["", "Confusion matrix (rows: Claude panel final; columns: open-weight panel):", ""]
    cm = vf["confusion"]
    L += table(["Claude \\ open-weight"] + cm["labels"] + ["total"],
               [[lab] + row + [sum(row)] for lab, row in zip(cm["labels"], cm["matrix"])]
               + [["total"] + [sum(r[i] for r in cm["matrix"]) for i in range(len(cm["labels"]))] + [vf["n"]]])
    r0 = s["vs_claude_r0maj"]
    L += ["", f"Like for like (both without deliberation), open-weight round-0 majority vs the Claude round-0 majority: "
          f"κ binary {f3(r0['kappa_binary'])}, κ 6-way {f3(r0['kappa_6way'])}, CRITICAL precision "
          f"{f3(r0['critical']['precision'])}, recall {f3(r0['critical']['recall'])}.", "",
          "## Round-0 agreement within each panel (same statements)", ""]
    L += table(["panel", "n", "Fleiss' κ 6-way", "Fleiss' κ binary", "unanimous 6-way", "unanimous binary",
                "mean pairwise κ 6-way", "mean pairwise κ binary"],
               [[name, x["n"], f3(x["fleiss_kappa_6way"]), f3(x["fleiss_kappa_binary"]), pct(x["unanimous_6way"]["rate"]),
                 pct(x["unanimous_binary"]["rate"]), f3(x["mean_pairwise_kappa_6way"]),
                 f3(x["mean_pairwise_kappa_binary"])]
                for name, x in (("open-weight (Mistral) judges", m0), ("Claude judges", c0))])
    L += ["", "## Per role (round 0)", "",
          "Each open-weight judge's round-0 labels vs the Claude panel's final labels, vs the Claude judge with the same "
          "role (round 0), and vs silver; last columns: the Claude judge of that role vs the Claude final labels (not "
          "independent of them: it is one of the five votes).", ""]
    rows = []
    for j, v in s["per_role"].items():
        a, b, c, d = v["vs_claude_final"], v["vs_claude_same_role_r0"], v["vs_silver"], v["claude_same_role_r0_vs_claude_final"]
        rows.append([j, v["n"], pct(a["accuracy_6way"]), f3(a["kappa_6way"]), f3(a["kappa_binary"]),
                     f3(a["critical"]["precision"]), f3(a["critical"]["recall"]), f3(b["kappa_6way"]), f3(b["kappa_binary"]),
                     f3(c["kappa_binary"]), f3(d["kappa_6way"]), f3(d["kappa_binary"])])
    L += table(["role", "n", "vs Claude final: agreement 6-way", "κ 6-way", "κ binary", "CRITICAL precision",
                "CRITICAL recall", "vs Claude same role: κ 6-way", "κ binary", "vs silver: κ binary",
                "Claude same role vs Claude final: κ 6-way", "κ binary"], rows)
    L += ["", "Round-0 label counts of the open-weight judges:", ""]
    L += table(["judge"] + list(LABELS) + ["confidence high / medium / low"],
               [[j] + [v["label_counts"][lab] for lab in LABELS] +
                [" / ".join(str(v["confidence_counts"].get(c, 0)) for c in ("high", "medium", "low"))]
                for j, v in comp["per_judge"].items()])
    sv, sb = s["silver"], s["silver"]["bootstrap_95"]
    L += ["", "## Agreement with the silver labels (real_dev rows only)", "",
          "Silver = the earlier LLM annotation (Claude Opus 5.5: two annotators and an adjudicator), so it is not "
          "independent of the Claude panel; reference = silver (CRITICAL recall and precision take it as the truth); "
          "same statements as above.", ""]
    L += table(pst.CMP_HEAD + ["κ binary 95% interval"],
               [pst._cmp_row("open-weight panel (round-0 majority)", sv["open_weight_panel"]) +
                [_ci(sb["open_weight_panel"], "kappa_binary")],
                pst._cmp_row("Claude panel final", sv["claude_final"]) + [_ci(sb["claude_final"], "kappa_binary")],
                pst._cmp_row("Claude panel round-0 majority", sv["claude_r0maj"]) + ["–"]])
    L += ["", "Label counts on the compared statements:", ""]
    L += table(["labels"] + list(LABELS),
               [[name] + [s["label_counts"][key][lab] for lab in LABELS]
                for name, key in (("open-weight panel", "open_weight_panel"), ("Claude final", "claude_final"),
                                  ("Claude round-0 majority", "claude_r0maj"), ("silver", "silver"))])
    L += ["", "## Reading", "",
          "* Exploratory and post hoc: one run of one open-weight model, chosen in the registration; it changes no "
          "registered label, threshold, model choice or result, and real_test is not touched.",
          "* Neither label set is ground truth. Agreement shows how far the Claude panel's labels are reproduced by a "
          "model of another family given the same prompts and notes; disagreement does not say which side is right.",
          "* The comparison is not symmetric: the open-weight judges are a 24B model in 4-bit with one greedy pass per "
          "note, no tools and no deliberation, and the panel prompts were validated (synthetic notes) with Claude judges "
          "only.",
          f"* CRITICAL is rare ({k['reference_critical']} Claude-panel CRITICAL statements in 20 notes), so precision, "
          "recall and the binary κ rest on few statements; the note-level intervals show that.", "",
          "## Messages", "",
          "System message: `prompts/panel/judge_<role>.md`, verbatim. User message: the launch text below, a blank line, "
          "the one-note packet (`consulttrace.panel.packets.render_packet`), then the reminder. Retry (once, only when "
          "the validator reports missing, invalid or duplicate ids): the reply as the assistant turn, then the retry "
          "text with the validator's report (warnings omitted).", "",
          "```text", s["procedure"]["launch_template"], "", s["procedure"]["reminder_template"], "",
          s["procedure"]["retry_template"], "```", ""]
    return "\n".join(L)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--pilot", type=int, metavar="N", help="only the first N notes, into build/panel_open_weight/pilot/ "
                                                           "(no results file)")
    ap.add_argument("--no-generate", action="store_true", help="use cached replies only (refuse if any is missing)")
    ap.add_argument("--root", type=Path, default=ROOT, help=argparse.SUPPRESS)
    a = ap.parse_args(argv)
    try:
        s = run(a.root, pilot=a.pilot, allow_generate=not a.no_generate)
    except PanelError as e:
        print(f"ERROR: {e}", file=sys.stderr)
        return 2
    if s is None:
        return 0
    vf, m0 = s["vs_claude_final"], s["round0_agreement"]["open_weight"]
    print(f"{s['scope']}: {s['completeness']['statements_with_open_weight_label']} of "
          f"{s['completeness']['statements']} statements labelled, {s['completeness']['judge_answers_unanswered']} "
          f"judge answers unanswered; runtime {s['runtime']['total_minutes']} min")
    print(f"vs Claude final: κ binary {pst.f3(vf['kappa_binary'])}, κ 6-way {pst.f3(vf['kappa_6way'])}, CRITICAL "
          f"precision {pst.f3(vf['critical']['precision'])}, recall {pst.f3(vf['critical']['recall'])}; open-weight "
          f"round-0 Fleiss κ {pst.f3(m0['fleiss_kappa_6way'])} (6-way), {pst.f3(m0['fleiss_kappa_binary'])} (binary)")
    print(f"wrote {RESULTS}.json and .md")
    return 0


if __name__ == "__main__":
    sys.exit(main())
