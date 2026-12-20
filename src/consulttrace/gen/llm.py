"""Thin wrapper around MLX-LM for reproducible, batched local generation with chat templates.

Speed-ups that matter on a shared GPU:
* the shared prompt prefix (system message + chat-template preamble) is prefilled ONCE and its KV cache is reused
  for every prompt (``prefix_cache=True``);
* thinking/reasoning modes are disabled (``enable_thinking=False``) unless a model needs a reasoning budget
  (gpt-oss uses ``reasoning_effort``).

Memory: MLX keeps freed buffers in a cache whose default limit is the whole memory limit. While a batch's KV caches grow,
the freed buffers pile up until the GPU runs out of memory (data-v2 pilot, 2026-12-17: gpt-oss-120b, batch 32, max_tokens
3800, Metal "Insufficient Memory"). The cache is therefore capped (env CT_MLX_CACHE_GB, default 4) and cleared after every
generate() call, as in the LoRA scorer. Memory management only: no generated token changes.
"""
from __future__ import annotations

import copy
import os
import re
import time

import mlx.core as mx
from mlx_lm import batch_generate, load
from mlx_lm.models.cache import make_prompt_cache
from mlx_lm.sample_utils import make_sampler

_THINK = re.compile(r"<think>.*?</think>\s*", re.S)
_GEMMA_THOUGHT = re.compile(r"<\|channel>thought.*?<channel\|>", re.S)


def cap_mlx_cache() -> float:
    """Bound MLX's buffer cache to CT_MLX_CACHE_GB (default 4) GiB; returns the cap in GiB."""
    gb = float(os.environ.get("CT_MLX_CACHE_GB", "4"))
    mx.set_cache_limit(int(gb * 1024 ** 3))
    return gb


class LocalLLM:
    def __init__(self, repo: str, reasoning_effort: str = "low"):
        self.repo = repo
        self.name = repo.split("/")[-1]
        self.cache_limit_gb = cap_mlx_cache()
        t0 = time.time()
        self.model, self.tokenizer = load(repo)
        self.load_seconds = time.time() - t0
        low = repo.lower()
        self.is_gpt_oss = "gpt-oss" in low
        self.reasoning_effort = reasoning_effort
        self._prefix: list[int] | None = None
        self._prefix_cache = None

    def encode(self, system: str, user: str) -> list[int]:
        msgs = [{"role": "system", "content": system}, {"role": "user", "content": user}]
        kwargs = {"enable_thinking": False}
        if self.is_gpt_oss:
            kwargs = {"reasoning_effort": self.reasoning_effort}
        try:
            ids = self.tokenizer.apply_chat_template(msgs, add_generation_prompt=True, **kwargs)
        except Exception:
            merged = [{"role": "user", "content": system + "\n\n" + user}]
            ids = self.tokenizer.apply_chat_template(merged, add_generation_prompt=True, **kwargs)
        if isinstance(ids, str):
            ids = self.tokenizer.encode(ids, add_special_tokens=False)
        return list(ids)

    def clean(self, text: str) -> str:
        text = _THINK.sub("", text)
        text = _GEMMA_THOUGHT.sub("", text)
        if self.is_gpt_oss:
            m = re.search(r"<\|channel\|>final<\|message\|>(.*)", text, re.S)
            if m:
                text = m.group(1)
            elif "<|channel|>analysis" in text:
                if "<|end|>" not in text:
                    return ""  # truncated inside the reasoning channel: no answer (counted as a parse failure downstream)
                text = text.split("<|end|>")[-1]
            text = re.sub(r"<\|[^|]+\|>", "", text)
        return text.strip()

    def _get_prefix_cache(self, prompts: list[list[int]]):
        """Longest common prefix of the batch (kept from the first call if still a prefix of every prompt)."""
        if self._prefix is not None and all(p[:len(self._prefix)] == self._prefix and len(p) > len(self._prefix) for p in prompts):
            return self._prefix, self._prefix_cache
        lcp = min(len(p) for p in prompts) - 1
        for p in prompts[1:]:
            i = 0
            while i < lcp and p[i] == prompts[0][i]:
                i += 1
            lcp = i
        if lcp < 64 or len(prompts) < 2:
            return None, None
        prefix = prompts[0][:lcp]
        cache = make_prompt_cache(self.model)
        for i in range(0, len(prefix), 1024):
            self.model(mx.array(prefix[i:i + 1024])[None], cache=cache)
            mx.eval([c.state for c in cache])
        self._prefix, self._prefix_cache = prefix, cache
        return prefix, cache

    def generate(self, pairs: list[tuple[str, str]], max_tokens: int = 1800, temp: float = 0.8, top_p: float = 0.95,
                 seed: int = 0, batch_size: int = 16, prefix_cache: bool = True) -> tuple[list[str], dict]:
        mx.random.seed(seed)
        prompts = [self.encode(s, u) for s, u in pairs]
        sampler = make_sampler(temp=temp, top_p=top_p)
        t0 = time.time()
        caches = None
        inputs = prompts
        n_cached = 0
        if prefix_cache:
            prefix, cache = self._get_prefix_cache(prompts)
            if prefix is not None:
                n_cached = len(prefix)
                inputs = [p[n_cached:] for p in prompts]
                caches = [copy.deepcopy(cache) for _ in prompts]
        res = batch_generate(self.model, self.tokenizer, inputs, prompt_caches=caches, max_tokens=max_tokens,
                             sampler=sampler, completion_batch_size=batch_size, prefill_batch_size=min(8, batch_size),
                             return_token_ids=True)
        dt = time.time() - t0
        mx.clear_cache()
        texts = [self.clean(t) for t in res.texts]
        n_out = [len(t) for t in (res.token_ids or [[]] * len(texts))]
        stats = {"seconds": dt, "n_prompt_tokens": [len(p) for p in prompts], "n_cached_prefix": n_cached,
                 "n_output_tokens": n_out, "throughput_tok_s": sum(n_out) / dt if dt else None}
        return texts, stats
