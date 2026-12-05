"""Sentence embeddings (all-mpnet-base-v2, CPU only) with an on-disk cache keyed by text hash.

Notes longer than the encoder window are split into ~180-word chunks; a note vector is the normalised mean of its
chunk vectors, so the whole note (not only its first 384 word pieces) contributes.
"""
from __future__ import annotations

import hashlib
import os
from pathlib import Path

import numpy as np

MODEL_NAME = "sentence-transformers/all-mpnet-base-v2"
CHUNK_WORDS = 180


def _key(t: str) -> str:
    return hashlib.sha1(t.encode("utf-8")).hexdigest()


class Embedder:
    def __init__(self, cache_dir: Path, model_name: str = MODEL_NAME, threads: int = 4):
        self.model_name = model_name
        self.threads = threads
        self.cache_path = Path(cache_dir) / f"emb_{model_name.split('/')[-1]}.npz"
        self.cache: dict[str, np.ndarray] = {}
        self._model = None
        self.n_computed = 0
        if self.cache_path.exists():
            z = np.load(self.cache_path, allow_pickle=False)
            self.cache = dict(zip(z["keys"].tolist(), z["vecs"]))

    def _load_model(self):
        if self._model is None:
            os.environ.setdefault("HF_HUB_OFFLINE", "1")
            os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")
            os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
            os.environ.setdefault("PYTORCH_ENABLE_MPS_FALLBACK", "0")
            import torch
            from sentence_transformers import SentenceTransformer

            torch.set_num_threads(self.threads)
            self._model = SentenceTransformer(self.model_name, device="cpu")
        return self._model

    def encode(self, texts: list[str], batch_size: int = 32) -> np.ndarray:
        keys = [_key(t) for t in texts]
        todo = {k: t for k, t in zip(keys, texts) if k not in self.cache}
        if todo:
            m = self._load_model()
            ks, ts = list(todo), list(todo.values())
            vecs = m.encode(ts, batch_size=batch_size, normalize_embeddings=True, show_progress_bar=False,
                            convert_to_numpy=True).astype(np.float32)
            self.cache.update(zip(ks, vecs))
            self.n_computed += len(ks)
            self.save()
        if not texts:
            return np.zeros((0, 768), dtype=np.float32)
        return np.stack([self.cache[k] for k in keys])

    def save(self) -> None:
        self.cache_path.parent.mkdir(parents=True, exist_ok=True)
        tmp = self.cache_path.with_name(self.cache_path.stem + ".tmp.npz")
        np.savez(tmp, keys=np.array(list(self.cache)), vecs=np.stack(list(self.cache.values())))
        tmp.replace(self.cache_path)

    def encode_notes(self, texts: list[str]) -> np.ndarray:
        chunks, owner = [], []
        for i, t in enumerate(texts):
            w = (t or "").split()
            for s in range(0, max(1, len(w)), CHUNK_WORDS):
                chunks.append(" ".join(w[s:s + CHUNK_WORDS]))
                owner.append(i)
        cv = self.encode(chunks)
        out = np.zeros((len(texts), cv.shape[1] if len(cv) else 768), dtype=np.float32)
        owner = np.asarray(owner)
        for i in range(len(texts)):
            v = cv[owner == i].mean(axis=0)
            out[i] = v / (np.linalg.norm(v) + 1e-12)
        return out
