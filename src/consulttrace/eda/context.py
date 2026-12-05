"""Shared, derived tables computed once per run and used by several objectives."""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import pandas as pd

from consulttrace.eda import textfeat as tf
from consulttrace.eda.data import EDAData, read_jsonl
from consulttrace.eda.style import FigureRegistry

REAL80 = "real (80 annotated)"
REAL_POOL = "real pool (unlabelled consults)"


@dataclass
class Ctx:
    d: EDAData
    reg: FigureRegistry
    stats: dict
    notes: pd.DataFrame            # note-level features for real80, real pool and kept synthetic notes
    st: pd.DataFrame               # statement rows (kept synthetic + real) with derived features
    embedder: object | None = None
    note_vecs: dict = field(default_factory=dict)
    flags: dict = field(default_factory=dict)
    cache: dict = field(default_factory=dict)      # intermediate results shared between steps (e.g. UMAP coordinates)

    @property
    def syn(self) -> pd.DataFrame:
        return self.st[self.st["source"] == "synthetic"]

    @property
    def real(self) -> pd.DataFrame:
        return self.st[self.st["source"] == "real"]

    def generators(self) -> list[str]:
        from consulttrace.eda.style import GENERATOR_COLORS
        have = set(self.notes.loc[self.notes["source"] == "synthetic", "group"])
        return [g for g in GENERATOR_COLORS if g in have] + sorted(have - set(GENERATOR_COLORS))

    def groups(self, pool: bool = True) -> list[str]:
        return [REAL80] + ([REAL_POOL] if pool else []) + self.generators()

    def vecs(self, ids: list[str]) -> np.ndarray:
        return np.stack([self.note_vecs[i] for i in ids]) if ids else np.zeros((0, 768), dtype=np.float32)


def _note_rows(d: EDAData) -> pd.DataFrame:
    rows = []
    for _, r in d.real_notes.iterrows():
        rows.append({"note_id": r["id"], "source": "real", "group": REAL80, "split": r["split"], "specialty": r["specialty"],
                     "specialty_group": r["specialty_group"], "generator": "human (MTSamples)", "text": r["text"]})
    pool = d.mts_pool[d.mts_pool["consult_like"] & ~d.mts_pool["in_real80"]]
    for _, r in pool.iterrows():
        rows.append({"note_id": r["id"], "source": "real_pool", "group": REAL_POOL, "split": "unlabelled_pool",
                     "specialty": "; ".join(r.get("specific_categories") or []) or "n/a", "specialty_group": "pool",
                     "generator": "human (MTSamples)", "text": r["text"]})
    kept = d.notes[d.notes["kept"]]
    for _, r in kept.iterrows():
        rec = d.records[r["note_id"]]
        rows.append({"note_id": r["note_id"], "source": "synthetic", "group": r["generator"], "split": r["split"],
                     "specialty": r["specialty"], "specialty_group": "synthetic", "generator": r["generator"],
                     "archetype_id": r["archetype_id"], "text": rec.get("note") or "", "format": r["format"],
                     "length": r["length"], "abbreviation": r["abbreviation"]})
    df = pd.DataFrame(rows)
    feats = pd.DataFrame([tf.note_features(t) for t in df["text"]])
    return pd.concat([df.reset_index(drop=True), feats], axis=1)


def _statement_rows(d: EDAData) -> pd.DataFrame:
    syn = d.syn_st.copy()
    real = d.real_st.copy()
    spans = pd.DataFrame(read_jsonl(d.paths.real_dir / "real80_statements.jsonl"))[["statement_id", "start", "end"]]
    real = real.merge(spans, on="statement_id", how="left")
    if len(syn):
        se = []
        for nid, grp in syn.groupby("note_id"):
            stmap = {s["idx"]: (s["start"], s["end"]) for s in d.records[nid].get("statements", [])}
            se += [(sid, *stmap.get(i, (None, None))) for sid, i in zip(grp["statement_id"], grp["idx"])]
        syn = syn.merge(pd.DataFrame(se, columns=["statement_id", "start", "end"]), on="statement_id", how="left")
        syn["uncertain"] = False
    st = pd.concat([syn, real], ignore_index=True, sort=False)
    st["section"] = st["section"].fillna("")
    st["section_cat"] = st["section"].map(tf.section_category)
    st["plan_sec"] = st["section"].map(tf.is_plan_section)
    st["n_words"] = st["text"].str.split().str.len()
    st["norm_text"] = st["text"].map(tf.normalize_statement)
    for k, rx in tf.CUES.items():
        st[f"cue:{k}"] = st["text"].str.contains(rx)
    st["any_cue"] = st[[f"cue:{k}" for k in tf.CUES]].any(axis=1)
    st["is_list_item"] = st["is_list_item"].fillna(False).astype(bool)
    st["binary"] = st["binary"].astype(int)
    return st


def build(d: EDAData, reg: FigureRegistry, use_embeddings: bool = True, threads: int = 4) -> Ctx:
    notes = _note_rows(d)
    st = _statement_rows(d)
    ctx = Ctx(d=d, reg=reg, stats={}, notes=notes, st=st)
    n_train = int(((d.notes["split"] == "train") & d.notes["kept"]).sum())
    ctx.flags = {"n_train_kept": n_train, "train_available": n_train >= 30,
                 "partial": bool(len(d.notes) < len(d.scen)), "embeddings": use_embeddings}
    if use_embeddings:
        from consulttrace.eda.embed import Embedder
        ctx.embedder = Embedder(d.paths.cache_dir, threads=threads)
        vecs = ctx.embedder.encode_notes(notes["text"].tolist())
        ctx.note_vecs = dict(zip(notes["note_id"], vecs))
    return ctx
