# code-llm — parser p2, real-dev-shot Llama, latency benchmark (final milestone)

Agent report, 2026-12-17. Scope: `src/consulttrace/baselines/llm_prompt.py` (edited), new
`src/consulttrace/baselines/reparse_llm.py`, new `src/consulttrace/eval/latency.py`, new `tests/test_llm_latency.py`.
No full run was made; no git commit. Large models (Llama-3.3-70B, gpt-oss-120b) were never loaded; GPU use was limited to
Qwen2.5-1.5B and Bio_ClinicalBERT smoke tests of a few seconds each.

**Test firewall.** No real_test reply, prediction, label or count was read, printed or computed. Every raw record was
filtered by split *and* by note id (real_test ids excluded explicitly; real_dev = the 20 `split == "real_dev"` notes of
`data/processed/real_statements_silver.jsonl`) before its reply or `parsed` field was touched. Disclosure: while listing
the keys of each `config.json`, its `parse_failures` value (an all-splits total that README §6 already publishes per
system) was displayed once; nothing was derived from it beyond what the README states.

## 1. Parser check (open point #16)

Stored raw replies of every `results/predictions/llm_*` folder, synthetic splits and real_dev only. One stored reply per
note in every folder (no superseded records in these splits); re-parsing the stored replies with the midterm parser (v1)
reproduces every stored `parsed` field, and every `n_statements` matches today's statement files.

| System | Split | Replies (notes) | v1 parse failures | Would parse with quoted integers | Parsed lists that change |
|---|---|---|---|---|---|
| llm_gptoss120b_zero | real_dev | 20 | 0 | 0 | 0 |
| llm_llama70b_zero | test_id / test_ood_generator / test_ood_specialty | 60 / 60 / 60 | 0 / 0 / 0 | 0 | 0 |
| llm_llama70b_zero | real_dev | 20 | 0 | 0 | 0 |
| llm_llama70b_few | test_id / test_ood_generator / test_ood_specialty | 60 / 60 / 60 | 0 / 0 / 0 | 0 | 0 |
| llm_llama70b_few | real_dev | 20 | 0 | 0 | 0 |
| llm_llama70b_rules_zero | real_dev | 20 | 0 | 0 | 0 |
| llm_qwen2.5-1.5b_zero | test_id / test_ood_generator / test_ood_specialty | 197 / 114 / 141 | 0 / 1 / 0 | 0 | 0 |
| llm_qwen2.5-1.5b_zero | real_dev | 20 | 3 | 0 | 0 |
| llm_qwen2.5-1.5b_few | test_id / test_ood_generator / test_ood_specialty | 197 / 114 / 141 | 1 / 1 / 1 | **1 / 0 / 1** | **1 / 0 / 1** |
| llm_qwen2.5-1.5b_few | real_dev | 20 | 1 | 0 | 0 |

* The two rescued replies are the known ones: `syn-pulmonology-00244` (test_id) answered ```` ```json ["22", "23"] ``` ````
  and `syn-infectious_disease-00050` (test_ood_specialty) answered `["24", "26", "27"]`. With the fix they read [22, 23]
  and [24, 26, 27]: 5 statements change from 0 to 1 and the two notes stop being parse failures.
* The 6 remaining failures are replies cut at the 200-token cap (`n_output_tokens` = 200, a run-away enumeration with no
  closing bracket); they stay failures (correctly: the answer is incomplete). Their `truncated_or_empty` field is missing
  because those records predate the flag. No failure contains a single-quoted list (`['22']`).
* No list that v1 parsed changes (by construction, see below).

**Fix (parser p2, `llm_prompt.PARSER_VERSION = "p2"`).** `parse_answer` runs the v1 code unchanged; only when v1's regex
finds no bracketed list of bare integers at all (v1 returns None) does it look for the last list whose elements are
integers in double quotes, digits only, optionally mixed with bare integers (`["22", "23"]`, `["3", 5]`). Then the same
`json.loads`, range filter 1..n and sorting as before. Consequences: every reply v1 could read parses identically
(including the None of unparseable lists such as `[1,,2]`); single quotes, non-digit strings (`["22a"]`, `[" 22"]`), floats,
trailing commas and truncated lists still fail.

**What p2 can change.** For the four Llama/gpt-oss systems every stored reply parsed under v1 (0 parse failures, as
published), so p2 cannot change any of their predictions on any split: their `_p2` folders are identical by construction.
Only the two Qwen-1.5B JSON baselines (exploratory) can change, on real_test in an unknown direction (not looked at), and
any new run (the real-dev-shot run is parsed with p2 from the start).

## 2. `baselines/reparse_llm.py`

Re-parses a system's stored replies with the current `parse_answer` into a NEW folder `<system>_p2` (default) for every
split in its `config.json` (`--splits` to restrict): the last stored reply per note, the same notes, statement order, row
fields and byte format as `llm_prompt.py`; the source folder is never modified; it refuses to overwrite (`--force`) and
refuses replies whose prompt version or statement list (`statements_sig`, `n_statements`) does not match the statement
files. Printing: aggregate counts for synthetic splits and real_dev; `real_test: written` and nothing else for real_test
(no per-split count is kept for it). `config.json` = the source config plus `parser_version`, `parse_failures` (written
splits, as `llm_prompt.py` counts it; read by `evaluate.py`), `reparsed_from` (source name, SHA-256 of its
`raw_responses.jsonl` and `config.json`, source parser) and `reparse_counts` (visible splits only).

Verified on synthetic + real_dev for all six systems (outputs in the scratch folder, §7): every written file is
byte-identical to the source file except `llm_qwen2.5-1.5b_few` test_id and test_ood_specialty, which differ in exactly the
two rescued notes (24 and 28 rows: `parse_failed` true → false; 2 and 3 statements `pred` 0 → 1). Not run for real_test.

## 3. Real-dev-shot Llama (`llm_prompt.py --mode realdev_shot`)

* **Prompt.** The base zero-shot prompt (`SYSTEM`, unchanged) + `WORKED EXAMPLES` with the registered notes
  `--shot-notes mts-3133,mts-3859` (default, in that order), rendered exactly like the synthetic few-shot examples
  (`with_examples`, shared with `--mode few`; the zero, few and rules prompts are verified identical to the stored midterm
  `system_prompt`s) but with ALL their statements (116 and 87) and the answer = the 1-based numbers of the statements with
  `binary` = 1 in `--shot-labels` (e.g. `data/processed/real_statements_panel_dev.jsonl`, not yet built).
* **Checks** (`build_realdev_shots`): each example note must be real_dev; the label file must segment it exactly like
  `--data` (same statement ids in the same order, same section and text); every statement needs a 0/1 `binary`; a text-free
  label file takes section and text from `--data`. Any mismatch stops the run.
* **Exclusion.** The two example notes are removed before sampling: never run, never in `raw_responses.jsonl` or
  `real_dev.jsonl`, listed in `config.json` → `excluded_note_ids` ({"real_dev": [mts-3133, mts-3859]}). real_test notes are
  predicted only.
* **Provenance** (`config.json`): `prompt_version` `llm_baseline_v1_realdevshot`, `parser_version` p2, `shot_note_ids`,
  `shot_examples` (statement counts and answers, no text), `shot_labels` (path and SHA-256 of the exact bytes read),
  `system_prompt_sha256` (exact prompt), `batch_size`, `max_tokens`. The stored `system_prompt` replaces the two notes'
  MTSamples text by placeholders (published-config rule, docs/publication_notes.md); raw records carry
  `system_prompt_sha256` and `n_cached_prefix`.
* **Resume safety.** A reply is reused only if made with the same system-prompt hash (other labels = another prompt); the
  prediction files never mix replies made with another prompt.
* **Token budget** (Llama-3.3 tokenizer, silver labels as a stand-in): system prompt 235 → 6,414 tokens; full prompts of
  the 18 evaluated real_dev notes 7,221–8,568 tokens (median 7,816; zero-shot: 1,042–2,389). KV cache ≈ 0.31 MiB/token (80
  layers × 8 KV heads × 128 × fp16 × K,V) → ≈ 3 GiB per sequence; with 37 GiB of weights, batch 2 should peak near 45–50 GiB (estimate).
  Default batch size 2 in this mode. The shared prefix (system prompt + template) is prefilled once from ALL prompts of
  the run, so batches whose notes share a first section do not trigger a new 6–7k-token prefill (zero/few/rules modes
  unchanged).
* **Evaluation caveat:** `eval/evaluate.py` `coverage()` will report "2 whole notes missing although the run did not sample
  notes" for this system's real_dev (exit code 2); see open issues. `configs/final_analysis.yaml` already lists
  `exclude_notes_dev: [mts-3133, mts-3859]` for `llama_realdev_shot`; its `pred_only` should be set to
  `llm_llama70b_realdevshot`.

## 4. Latency benchmark (`eval/latency.py`)

Per system, in its own subprocess (`HF_HUB_OFFLINE=1`): load (timed) → one-off setup (LLMs: the shared system prompt is
prefilled once, as in the runs) → 1 warm-up note (untimed) → every other note on its own, timed (all statements of a note
per call for BERT / Qwen scores; one note per `generate` call, greedy, the runs' token caps for LLMs). Same notes for every
system (the 20 real_dev notes; the real-dev-shot examples included — nothing is kept). Reported: wall seconds of the timed
notes, seconds per note, statements per second, per-note min/median/max, LLM token counts, peak memory (MLX
`get_peak_memory` over load + inference; PyTorch MPS: max of `torch.mps.driver_allocated_memory` sampled after load and
after every note; process peak RSS), weights on disk (HF cache snapshot at the pinned revision; checkpoint / final
`adapters.safetensors`), load time, hardware (`sysctl machdep.cpu.brand_string`, `hw.memsize`, GPU cores), software
versions, load averages (shared GPU), and `cost: "local hardware, $0 API"` (no energy estimate). LoRA/twin use the final
scoring path: `lora_qwen.set_score_dtype(model, "float32")` (present now; materialised inside the load time), batch 16;
`--lora-score-dtype bfloat16` measures the v1 path. Systems: `bioclinicalbert`, `bioclinicalbert_ens`,
`qwen2.5-1.5b_lora`, `qwen2.5-1.5b_lora_ens`, `qwen2.5-1.5b_yesno_zero`, `llm_llama70b_zero`, `llm_gptoss120b_zero`,
`llm_llama70b_realdevshot`, `llm_qwen2.5-1.5b_zero`. `--notes real_test` is refused. Outputs hold no note text and no
prediction.

## 5. Tests (`tests/test_llm_latency.py`, 21 tests, no model loaded)

Parser: the two quoted replies and mixed/out-of-range lists; rejections (single quotes, non-digits, floats, trailing comma,
truncation); identity with a verbatim copy of v1 on fixed cases + 5,000 seeded random strings wherever v1 finds a list.
Real-dev-shot: labels taken from the label file (not `--data`), prompt order, text-free label file, segmentation / split /
label / text mismatches refused; an end-to-end `main()` with a fake LLM: examples never sent nor predicted, exact system
prompt and hash, quoted reply read by p2, provenance and redaction in `config.json`, one prefix prefill, resume, and a
full re-run after a label change. Reparse: new folder, untouched source, visible-split counts only, `real_test: written`,
a `--splits` run that never reads a real_test reply, stale statement lists refused. Latency: fake clock (load, setup and
warm-up excluded; seconds/note, statements/s, per-note stats, tokens/s), report schema (`latency.json` keys, `latency.md`
table and failure row), real_test refused, the LLM runner's prefix caching and real-dev-shot prompt with a fake
`LocalLLM`, plus the `LocalLLM` methods it relies on. Full suite: 94 passed (`pytest -q`, with the other agents' tests).

## 6. Commands for the full runs (from the project root)

```bash
# (1) Real-dev-shot Llama — GPU queue, alone on the GPU (≈ 15–30 min); needs data/processed/real_statements_panel_dev.jsonl
PYTHONPATH=src .venv/bin/python -u -m consulttrace.baselines.llm_prompt --model llama-3.3-70b --mode realdev_shot \
    --shot-labels data/processed/real_statements_panel_dev.jsonl --data data/processed/real_statements_silver.jsonl \
    --splits real_dev,real_test --name llm_llama70b_realdevshot --batch-size 2 >> logs/llama_realdevshot.log 2>&1
#     dev-only check afterwards (prints nothing from real_test):
PYTHONPATH=src .venv/bin/python -c "import json; d='results/predictions/llm_llama70b_realdevshot/'; c=json.load(open(d+'config.json')); \
n={json.loads(l)['note_id'] for l in open(d+'real_dev.jsonl')}; print(c['shot_note_ids'], c['excluded_note_ids'], c['shot_labels'], \
c['prompt_version'], len(n), 'real_dev notes; examples present:', sorted(n & set(c['shot_note_ids'])))"

# (2) Re-parse with p2 (CPU, seconds each) — after the fix is registered; writes results/predictions/<system>_p2/
for s in llm_llama70b_zero llm_gptoss120b_zero llm_llama70b_few llm_llama70b_rules_zero llm_qwen2.5-1.5b_zero llm_qwen2.5-1.5b_few; do
  PYTHONPATH=src .venv/bin/python -m consulttrace.baselines.reparse_llm --system "$s"
done
#     (llm_llama70b_realdevshot is parsed with p2 already: no re-parse.)

# (3) Latency and cost — GPU queue, alone on the GPU (≈ 20–40 min, mostly the two large LLMs) → results/final/latency.{json,md}
PYTHONPATH=src .venv/bin/python -u -m consulttrace.eval.latency --notes real_dev \
    --systems bioclinicalbert bioclinicalbert_ens qwen2.5-1.5b_lora qwen2.5-1.5b_lora_ens qwen2.5-1.5b_yesno_zero \
              llm_llama70b_zero llm_gptoss120b_zero llm_llama70b_realdevshot \
    --shot-labels data/processed/real_statements_panel_dev.jsonl
```

## 7. Smoke results (scratch folder outside the repository)

`/tmp` was not writable for this agent (environment rule), so smoke outputs went to the agent session folder,
`~/.copilot/chats/2026-11-28/<session>/ct_smoke/code_llm/` (never `results/`): `reparse/` (six `_p2` folders, synthetic +
real_dev), `realdev_shot/` (toy label file + two runs), `latency/`, `latency_inprocess/`, and `parser_check.py` (the
firewall-filtered scan behind the table in §1).

* **Real-dev-shot, Qwen2.5-1.5B, toy labels** (the silver labels of the two notes with statement 1 forced to CRITICAL, to
  show the answers come from the label file): 1 note (mts-1896, 53 statements; 4 s end to end): 2 shots, examples excluded,
  answers `[1, 102, 106, 107, 108, 109, 114, 115]` and `[1, 66]` in `shot_examples`, 7,914 prompt tokens (Qwen
  tokenizer), reply `[]`, redacted prompt + hashes in `config.json`. 2 notes (mts-1896, mts-4439): the prefix cache holds
  6,745 tokens for both notes; mts-1896's reply is the same as without the cache.
* **Latency, BERT + Qwen twin, 2 real_dev notes** (1 warm-up mts-1777, 1 timed mts-1786 with 71 statements; smoke numbers,
  not results): `bioclinicalbert` (MPS, float32) load 2.8 s, 0.21 s/note, ≈ 345 statements/s, MPS peak 2.0 GiB, weights
  0.40 GiB; `qwen2.5-1.5b_yesno_zero` (MLX, float32 scoring, batch 16) load 3.2 s, 0.84 s/note, ≈ 84 statements/s, MLX peak
  7.2 GiB (6.2 GiB float32 weights after load), weights 2.88 GiB. Hardware string: "Apple M5 Max, 40-core GPU, 128 GiB
  unified memory, macOS 27.2.1". The `--in-process` mode gives the same numbers; `--notes real_test` is refused.

## 8. Open issues

1. **evaluate.py coverage** (not my file): `coverage()` flags the two excluded example notes of `llm_llama70b_realdevshot`
   as "whole notes missing" (exit code 2). Suggested fix: subtract `config.json` → `excluded_note_ids[split]` from the
   gold notes of that split. `final_analysis` handles it through `exclude_notes_dev`.
2. **Shot labels**: `data/processed/real_statements_panel_dev.jsonl` does not exist yet. The registration says "with their
   gold labels"; the label set actually used is whatever `--shot-labels` supplies (its SHA-256 is recorded) — the amendment
   that switches to panel labels should name it for the examples too.
3. **`_p2` folders and the test lock**: their real_test files are new, so `test_lock` allows them only under rule (b) (final
   panel labels after the freeze); include the chosen `_p2` folders in the freeze manifest.
4. **Single-quoted lists** (`['22']`) remain failures under p2 (none in the accessible splits); widening is a separate
   decision to make before any real_test reply is read.
5. **Latency caveats**: shared GPU (load averages recorded); load time depends on the OS file cache (the second 70B load is
   warm); per-note latency at batch 1 is not the batched throughput of the experiment runs; the MPS figure is a driver
   allocation (allocator cache included), not identical to MLX's peak; LoRA ensembles load the base model once per member
   (no weight sharing); gpt-oss output tokens include its reasoning.
6. `llm_prompt.py` now also writes `parser_version` in new raw records and `config.json` (the parser of the stored replies;
   "v1" for midterm records). The midterm folders were not touched.
