# Generator pilot (2026-11-28) — how the synthetic-data generators were chosen

Synthetic-data guide step 13 ("try a few methods, keep the best") and steps 10–11 ("make a little, then look;
debug on a few before scaling"). All candidates are local open-weight models run with MLX on the same Apple M5 Max,
**which was shared with other GPU jobs during the whole project** (throughputs below are therefore lower than
on an idle machine, but comparable with each other).

## Round 1 — prompt v1 (items block + note), 3 notes per model

* Qwen3.6-35B-A3B copied the knowledge-base shorthand as the "sentence" ("apixaban 5 mg orally twice daily…"), then
  paraphrased it inside the note, so verbatim matching failed.
* Gemma-4-26B-A4B silently ran its *thinking* mode (MLX-LM enables it unless `enable_thinking=False` is passed),
  spending hundreds of tokens before writing → fixed in `gen/llm.py`.

## Round 2 — prompt v2 (inline `[[c1]]…[[/c1]]` tags), 8 notes per model

Only 2/8 Qwen notes had well-formed tags; models used tags as **prefix or suffix markers**, which could attach a
label to the wrong sentence. Rejected: label correctness is the core claim of the dataset.

## Round 3 — prompt v3 (static system prompt + `<items>` block + note that copies each sentence), 8 identical scenarios (one per specialty)

| Generator | Notes passing all checks | Items verbatim | Items near-verbatim | Median words | Throughput (tok/s, batch 8, shared GPU) | Mean output tokens |
|---|---|---|---|---|---|---|
| gemma-4-26b-a4b | 6/8 | 58/59 | 0/59 | 264 | 23.2 | 632 |
| gpt-oss-120b | 6/8 | 66/69 | 1/69 | 465 | 43.9 | 1267 |
| qwen3.6-35b-a3b | 2/8 | 50/60 | 1/60 | 364 | 22.8 | 835 |
| nemotron-3.5-30b-a3b | 1/8 | 43/69 | 6/69 | 610 | 48.1 | 1190 |
| glm-4.7-flash | 0/8 | 0/0 | 0/0 | 0 | 39.8 | 1022 |

Qualitative reading of all 40 pilot notes:
* **Gemma-4** — the most natural clinical prose (digits, realistic plan lines), but notes were short (median 264
  words vs. a median of 576 in the real MTSamples consult pool) → the length instruction was strengthened
  ("at least N words, include the usual sections").
* **gpt-oss-120b** — realistic, well-sectioned notes; occasionally adds extra in-hospital plan lines
  (e.g. "consider additional beta-blocker titration") → caught by the second-model audit.
* **Qwen3.6** — paraphrases items inside the note and produces some odd phrasing ("Transthroid echocardiogram",
  "Status-post losartan … held since arrival"); spelled numbers out in words under prompt v1.
* **Nemotron-3.5** — fast, but copies the shorthand, repeats content and **adds unplanted follow-up
  recommendations** (label contamination).
* **GLM-4.7-Flash** — breaks the output format (wrong item ids, `</items0>`, duplicated items).

## Decision

| Role | Model | Why |
|---|---|---|
| Training generator 1 | Gemma-4-26B-A4B (Google) | Best prose; high verbatim compliance; fast MoE |
| Training generator 2 | gpt-oss-120b (OpenAI, open weights) | Best structure/length; high compliance; different family |
| Held-out test generator | Qwen3.6-35B-A3B (Alibaba) | Third family, acceptable quality; never used for training (retries up to 3 attempts) |
| Audit | cross-family: gpt-oss audits Gemma and Qwen notes, Gemma audits gpt-oss notes | No model audits its own notes |
| Rejected | Nemotron-3.5, GLM-4.7-Flash | Contamination / format failures |

Notes that fail a check are regenerated with a new seed (≤3 attempts); pass rates per generator and attempt are
reported in the EDA (label-quality section).
