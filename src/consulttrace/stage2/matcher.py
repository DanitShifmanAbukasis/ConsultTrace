"""Detector (a): lexical / embedding matcher (no LLM).

For every recommendation unit, the similarity to its best-matching letter sentence:
  * lexical   - rapidfuzz token-set ratio (default processor: lower-case, punctuation removed), scaled to 0-1;
  * embedding - cosine similarity of sentence-transformers all-mpnet-base-v2 embeddings (normalised).
A unit is flagged OMITTED when its best similarity is below a threshold chosen on the dev-split letters only (max F2
for OMITTED, oracle recommendations); the same threshold is used end-to-end.

Letters are cleaned of markdown emphasis and segmented with the Stage-1 segmenter (`consulttrace.segment`); header lines
and fragments with fewer than `min_tokens` word tokens (salutations, signatures, one-word diagnosis list items) are
skipped.
"""
from __future__ import annotations

import os
import re
import unicodedata
from collections.abc import Callable

import numpy as np
from rapidfuzz import fuzz
from rapidfuzz.utils import default_process
from sklearn.metrics import average_precision_score, roc_auc_score

from consulttrace.segment import segment_note
from consulttrace.stage2.data import _DASHES, _SPACES, Letter, Unit, normalize_text
from consulttrace.stage2.metrics import prf

MATCHERS = ("lexical", "embedding")
WORD = re.compile(r"[A-Za-z0-9]+")


def clean_letter(text: str) -> str:
    t = unicodedata.normalize("NFC", text or "")
    t = _DASHES.sub("-", _SPACES.sub(" ", t))
    t = re.sub(r"\*\*|__", "", t)
    return re.sub(r"(?m)^[ \t]*#{1,6}[ \t]*", "", t)


def letter_sentences(text: str, min_tokens: int = 4) -> list[str]:
    out = []
    for s in segment_note(clean_letter(text)):
        if s.is_header:
            continue
        t = normalize_text(s.text)
        if len(WORD.findall(t)) >= min_tokens:
            out.append(t)
    return out


def lexical_similarities(rec: str, sentences: list[str]) -> np.ndarray:
    return np.array([fuzz.token_set_ratio(rec, s, processor=default_process) / 100.0 for s in sentences], dtype=float)


class SentenceEmbedder:
    """all-mpnet-base-v2 from the local Hugging Face cache (offline), normalised embeddings, deterministic on CPU.
    Vectors are memoised in memory, so repeated calls only encode new texts."""

    def __init__(self, model_name: str = "sentence-transformers/all-mpnet-base-v2", device: str = "cpu", threads: int = 4):
        self.model_name, self.device, self.threads = model_name, device, threads
        self._model = None
        self._memo: dict[str, np.ndarray] = {}

    def __call__(self, texts: list[str]) -> np.ndarray:
        todo = sorted({t for t in texts if t not in self._memo})
        if todo:
            if self._model is None:
                os.environ.setdefault("HF_HUB_OFFLINE", "1")
                os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")
                os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
                import torch
                from sentence_transformers import SentenceTransformer

                torch.set_num_threads(self.threads)
                self._model = SentenceTransformer(self.model_name, device=self.device)
            vecs = self._model.encode(todo, batch_size=64, normalize_embeddings=True, show_progress_bar=False,
                                      convert_to_numpy=True).astype(np.float32)
            self._memo.update(zip(todo, vecs))
        if not texts:
            return np.zeros((0, 768), dtype=np.float32)
        return np.stack([self._memo[t] for t in texts])


def score_settings(letters: dict[str, Letter], settings: dict[str, dict[str, list[Unit]]],
                   embed: Callable[[list[str]], np.ndarray], min_tokens: int = 4
                   ) -> tuple[dict[str, dict[str, list[dict]]], dict[str, list[str]]]:
    """(setting -> letter_id -> one dict per unit with the best similarity and best sentence index for each matcher,
    letter_id -> the letter sentences used)."""
    sentences = {lid: letter_sentences(lt.text, min_tokens) for lid, lt in letters.items()}
    texts = sorted({t for ss in sentences.values() for t in ss} |
                   {u.text for units in settings.values() for us in units.values() for u in us})
    vecs = embed(texts)
    index = {t: i for i, t in enumerate(texts)}
    memo: dict[tuple[str, str], dict] = {}
    out: dict[str, dict[str, list[dict]]] = {}
    for setting, by_letter in settings.items():
        out[setting] = {}
        for lid, units in by_letter.items():
            sents = sentences[lid]
            rows = []
            for u in units:
                key = (lid, u.text)
                if key not in memo:
                    if sents:
                        lex = lexical_similarities(u.text, sents)
                        emb = vecs[[index[s] for s in sents]] @ vecs[index[u.text]]
                        memo[key] = {"lexical": float(lex.max()), "lexical_best": int(lex.argmax()),
                                     "embedding": float(emb.max()), "embedding_best": int(emb.argmax())}
                    else:
                        memo[key] = {"lexical": 0.0, "lexical_best": None, "embedding": 0.0, "embedding_best": None}
                rows.append(dict(memo[key], unit_id=u.unit_id))
            out[setting][lid] = rows
    return out, sentences


def select_threshold(scores: list[float], omitted: list[int], beta: float = 2.0) -> dict:
    """Threshold t (flag OMITTED iff score < t) with the highest F-beta for OMITTED; ties -> the lower t (fewer flags).

    Candidates: below the lowest score (flag nothing), midpoints between consecutive distinct scores, and above the
    highest score (flag everything)."""
    s = np.asarray(scores, dtype=float)
    y = np.asarray(omitted, dtype=int)
    if len(s) == 0 or y.sum() == 0:
        raise ValueError("threshold selection needs at least one OMITTED unit")
    u = np.unique(s)
    cands = np.concatenate([[u[0]], (u[:-1] + u[1:]) / 2.0, [np.nextafter(u[-1], np.inf)]])
    best, best_key = None, None
    for t in cands:
        flag = s < t
        tp = int((flag & (y == 1)).sum())
        fp = int((flag & (y == 0)).sum())
        fn = int((~flag & (y == 1)).sum())
        m = prf(tp, fp, fn, beta=beta)
        key = (round(m["fbeta"], 12), -t)
        if best_key is None or key > best_key:
            best_key = key
            best = {"threshold": float(t), "tp": tp, "fp": fp, "fn": fn, "recall": m["recall"],
                    "precision": m["precision"], "f1": m["f1"], "f2": m["f2"]}
    best.update({"n_units": int(len(s)), "n_omitted": int(y.sum()), "beta": beta})
    return best


def ranking_metrics(scores: list[float], omitted: list[int]) -> dict:
    """Threshold-free: a LOW similarity should rank OMITTED units first."""
    y = np.asarray(omitted, dtype=int)
    if y.sum() == 0 or y.sum() == len(y):
        return {"pr_auc": None, "roc_auc": None, "prevalence": float(y.mean()) if len(y) else None}
    neg = -np.asarray(scores, dtype=float)
    return {"pr_auc": float(average_precision_score(y, neg)), "roc_auc": float(roc_auc_score(y, neg)),
            "prevalence": float(y.mean())}
