"""Classical trained baseline: TF-IDF (word 1-2 grams + char 3-5 grams + section token) -> logistic regression.

Trained on the synthetic TRAIN split only; C and the decision threshold are chosen on synthetic DEV.
"""
from __future__ import annotations

import re

import numpy as np
from scipy.sparse import hstack
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression


def _sec_token(sec: str) -> str:
    s = (sec or "NONE").upper()
    if re.search(r"RECOMMEND", s):
        return "SEC_RECS"
    if re.search(r"PLAN|A/P", s):
        return "SEC_PLAN"
    if re.search(r"IMPRESSION|ASSESSMENT", s):
        return "SEC_ASSESS"
    if re.search(r"HISTORY OF PRESENT|HPI|SUBJECTIVE", s):
        return "SEC_HPI"
    if re.search(r"PAST|MEDICATION|ALLERG|SOCIAL|FAMILY", s):
        return "SEC_HIST"
    if re.search(r"EXAM|VITAL|LAB|DATA|OBJECTIVE|STUD|IMAGING", s):
        return "SEC_DATA"
    return "SEC_OTHER"


def featurize_text(r: dict) -> str:
    return f"{_sec_token(r.get('section', ''))} {r['text']}"


class TfidfLR:
    def __init__(self, C: float = 1.0, seed: int = 0):
        self.C = C
        self.word = TfidfVectorizer(ngram_range=(1, 2), min_df=2, sublinear_tf=True, lowercase=True)
        self.char = TfidfVectorizer(analyzer="char_wb", ngram_range=(3, 5), min_df=3, sublinear_tf=True, lowercase=True,
                                    max_features=200000)
        self.clf = LogisticRegression(C=C, class_weight="balanced", max_iter=3000, random_state=seed)

    def _x(self, rows: list[dict], fit: bool = False):
        docs = [featurize_text(r) for r in rows]
        if fit:
            return hstack([self.word.fit_transform(docs), self.char.fit_transform(docs)]).tocsr()
        return hstack([self.word.transform(docs), self.char.transform(docs)]).tocsr()

    def fit(self, rows: list[dict]) -> "TfidfLR":
        X = self._x(rows, fit=True)
        y = np.array([r["binary"] for r in rows])
        self.clf.fit(X, y)
        return self

    def predict_proba(self, rows: list[dict]) -> np.ndarray:
        return self.clf.predict_proba(self._x(rows))[:, 1]

    def top_features(self, k: int = 25) -> dict:
        names = np.concatenate([self.word.get_feature_names_out(), self.char.get_feature_names_out()])
        coef = self.clf.coef_[0]
        order = np.argsort(coef)
        return {"positive": [(names[i], float(coef[i])) for i in order[::-1][:k]],
                "negative": [(names[i], float(coef[i])) for i in order[:k]]}
