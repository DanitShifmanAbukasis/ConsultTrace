"""Representative examples, a seeded random sample, and difficult / ambiguous samples (HTML snippets for the report)."""
from __future__ import annotations

import pandas as pd

from consulttrace.eda import style as S
from consulttrace.eda.context import Ctx
from consulttrace.eda.util import esc, html_table

TAG = {**S.LABEL_ABBR, "OTHER": ""}


def render_spans(note: str, spans: list[dict], lo: int = 0, hi: int | None = None) -> str:
    """Note text with every statement span highlighted by label (OTHER left plain)."""
    hi = len(note) if hi is None else hi
    out, pos = [], lo

    def _s(v):
        return v if isinstance(v, str) and v else None
    for s in sorted(spans, key=lambda x: x["start"]):
        if s["start"] is None or s["end"] <= lo or s["start"] >= hi:
            continue
        a, b = max(int(s["start"]), lo), min(int(s["end"]), hi)
        if a < pos:
            continue
        out.append(esc(note[pos:a]))
        t = s["type"]
        sub, iid, unc = _s(s.get("subtype")), _s(s.get("item_id")), bool(s.get("uncertain") is True or s.get("uncertain") == 1)
        if t == "OTHER":
            out.append(esc(note[a:b]))
        else:
            tag = TAG[t] + (f"·{sub.replace('_', ' ').lower()}" if t == "CRITICAL" and sub else "")
            tag += f" ({iid})" if iid else ""
            tag += " ?" if unc else ""
            cls = f"st t-{t}" + (" planted" if iid else "") + (" unc" if unc else "")
            title = f"{S.label_name(t)}{' / ' + sub if sub else ''}{' · planted ' + iid if iid else ''}{' · uncertain' if unc else ''}"
            out.append(f'<span class="{cls}" title="{esc(title)}">{esc(note[a:b])}<sup>{esc(tag)}</sup></span>')
        pos = b
    out.append(esc(note[pos:hi]))
    return "".join(out)


def legend_html() -> str:
    items = "".join(f'<span class="st t-{t}">{S.label_name(t)} ({S.LABEL_ABBR[t]})</span> ' for t in ["CRITICAL", "INPATIENT_PLAN", "DONE_INPATIENT", "RULED_OUT", "HISTORY"])
    return (f'<p class="legend">Colour = label: {items}; unmarked text = OTHER. Superscript = label · subtype (planted item id); '
            '<span class="st t-CRITICAL unc">dashed outline</span> = still uncertain after adjudication.</p>')


def _pick_synthetic(ctx: Ctx) -> list[str]:
    d = ctx.d
    n = d.notes[d.notes["kept"]].copy()
    if n.empty:
        return []
    sc = d.scen.set_index("scenario_id")
    it = d.scen_items
    has_ip = set(it.loc[it["type"] == "INPATIENT_PLAN", "scenario_id"])
    in_plan = set(it.loc[(it["label"] != "CRITICAL") & (it["type"] != "INPATIENT_PLAN") & it["placed_in_plan"].fillna(False), "scenario_id"])
    n["score"] = (n["note_id"].isin(has_ip).astype(int) + n["note_id"].isin(in_plan).astype(int)
                  + (n["note_id"].map(sc["n_matched"]) >= 1).astype(int) + (n["split"] == "dev").astype(int) * 2)
    n["dist"] = (n["n_words"] - 380).abs()
    picks = []
    for g in [g for g in S.GENERATOR_COLORS if g in set(n["generator"])][:2]:
        c = n[n["generator"] == g].sort_values(["score", "dist", "note_id"], ascending=[False, True, True])
        if len(c):
            picks.append(c["note_id"].iloc[0])
    if len(picks) < 2:
        rest = n[~n["note_id"].isin(picks)].sort_values(["score", "dist", "note_id"], ascending=[False, True, True])
        picks += rest["note_id"].head(2 - len(picks)).tolist()
    return picks


def synthetic_example(ctx: Ctx, nid: str) -> dict:
    d = ctx.d
    rec = d.records[nid]
    sc = d.scen_by_id[nid]
    st = ctx.syn[ctx.syn["note_id"] == nid]
    spans = st[["start", "end", "type", "subtype", "item_id", "uncertain"]].to_dict(orient="records")
    fin = {it["item_id"]: it for it in rec.get("items", [])}

    def lab(it):
        return S.label_name(it["label"]) if it["label"] != "CRITICAL" else f"CRITICAL / {it['type']}"
    items = pd.DataFrame([{"item": it["item_id"], "planned label": lab(it),
                           "final label": (lab(fin[it["item_id"]]) + f" (KB rule {fin[it['item_id']]['kb_correction']})"
                                           if fin.get(it["item_id"], {}).get("kb_correction") else "= planned"),
                           "planned content (KB)": it["content"], "placement": it["section"],
                           "look-alike": "yes" if it.get("matched_entity") else ("" if it["label"] == "CRITICAL" else "no"),
                           "phrasing": it["phrasing"]} for it in sc["items"]])
    meta = (f"{nid} · {S.GENERATOR_SHORT.get(rec['generator'], rec['generator'])} · split {S.split_name(sc['split'])} · {sc['specialty_display']} · "
            f"archetype '{sc['archetype_title']}' · format {sc['style']['format']}, {sc['style']['length']} ({rec.get('n_words')} words), "
            f"abbreviation {sc['style']['abbreviation']} · {len(st)} statements, {int(st['binary'].sum())} CRITICAL")
    return {"kind": "synthetic", "note_id": nid, "meta": meta, "html": render_spans(rec["note"], spans), "items_html": html_table(items)}


def _pick_real(ctx: Ctx) -> list[str]:
    r = ctx.real
    g = r.groupby("note_id").agg(split=("split", "first"), crit=("binary", "sum"), ip=("type", lambda s: (s == "INPATIENT_PLAN").sum()),
                                 di=("type", lambda s: (s == "DONE_INPATIENT").sum()), n=("binary", "size"), spec=("specialty", "first"))
    g = g[(g["split"] == "real_dev") & (g["crit"] >= 2) & (g["ip"] >= 2)]
    if g.empty:
        g = r.groupby("note_id").agg(split=("split", "first"), crit=("binary", "sum"), n=("binary", "size"), spec=("specialty", "first"))
        g = g[g["crit"] >= 1]
    g = g.assign(d=(g["n"] - 45).abs()).sort_values(["d"])
    picks, specs = [], set()
    for nid, row in g.iterrows():
        if row["spec"] in specs:
            continue
        picks.append(nid)
        specs.add(row["spec"])
        if len(picks) == 2:
            break
    return picks


def real_example(ctx: Ctx, nid: str, max_statements: int = 32) -> dict:
    rn = ctx.d.real_notes.set_index("id").loc[nid]
    st = ctx.real[ctx.real["note_id"] == nid].sort_values("idx")
    plan_idx = st.index[st["plan_sec"]]
    first = st.index.get_loc(plan_idx[0]) if len(plan_idx) else max(0, len(st) - max_statements)
    a = max(0, min(first - 3, len(st) - max_statements))
    sub = st.iloc[a:a + max_statements]
    lo, hi = int(sub["start"].min()), int(sub["end"].max())
    spans = st[["start", "end", "type", "subtype", "item_id", "uncertain"]].to_dict(orient="records")
    meta = (f"{nid} · MTSamples '{rn['sample_name']}' · consultant {rn['specialty']} · split {S.split_name(rn['split'])} · {rn['n_words']} words · "
            f"excerpt: statements {a + 1}–{a + len(sub)} of {len(st)} · labels: {ctx.d.real_label_set} (A/B LLM annotation + adjudication)")
    html = ("… " if a > 0 else "") + render_spans(rn["text"], spans, lo, hi) + (" …" if a + len(sub) < len(st) else "")
    return {"kind": "real", "note_id": nid, "meta": meta, "html": html}


def random_sample(ctx: Ctx, n: int = 10, seed: int = 0) -> str:
    parts = []
    for src, df in (("synthetic", ctx.syn), ("real", ctx.real)):
        if df.empty:
            continue
        s = df.sample(min(n, len(df)), random_state=seed)
        parts.append(s.assign(source=src)[["source", "statement_id", "section", "text", "type", "subtype"]])
    if not parts:
        return ""
    t = pd.concat(parts).fillna("")
    t["label"] = [f'<span class="pill t-{ty}">{S.label_name(ty)}{" / " + sb if sb else ""}</span>' for ty, sb in zip(t["type"], t["subtype"])]
    return html_table(t[["source", "statement_id", "section", "text", "label"]], raw_cols={"label"})


def difficult(ctx: Ctx) -> list[dict]:
    d = ctx.d
    out = []
    adj = d.adjudications
    if not adj.empty:
        a = adj.merge(d.real_v1[["statement_id", "split", "section", "text", "note_id"]], on="statement_id", how="left")
        a["dev_first"] = (a["split"] != "real_dev").astype(int)
        W = {r["statement_id"]: r for r in d.worklist.to_dict(orient="records")}
        a["A"] = a["statement_id"].map(lambda s: W.get(s, {}).get("A", {}).get("label", "(agreed)"))
        a["B"] = a["statement_id"].map(lambda s: W.get(s, {}).get("B", {}).get("label", "(agreed)"))
        a["final"] = [f"{S.label_name(l)}{' / ' + s if isinstance(s, str) and s else ''}" for l, s in zip(a["label"], a["subtype"])]
        flip = a[((a["A"] == "CRITICAL") == (a["B"] == "CRITICAL")) & ((a["A"] == "CRITICAL") != (a["label"] == "CRITICAL")) & (a["A"] != "(agreed)")]
        sweep = a[a["A"] == "(agreed)"]
        a["A"], a["B"] = a["A"].map(lambda v: S.label_name(v) if v != "(agreed)" else v), a["B"].map(lambda v: S.label_name(v) if v != "(agreed)" else v)
        flip, sweep = a.loc[flip.index], a.loc[sweep.index]
        unc = a[a["uncertain"].fillna(False).astype(bool)].sort_values(["dev_first", "statement_id"]).head(12)
        out.append({"title": f"Real statements still uncertain after adjudication ({int(a['uncertain'].fillna(False).astype(bool).sum())} in total; dev first)",
                    "html": html_table(unc[["statement_id", "split", "section", "text", "A", "B", "final", "rule", "rationale"]])})
        flips = pd.concat([flip, sweep]).sort_values(["dev_first", "statement_id"]).head(10)
        out.append({"title": f"Binary label decided by adjudication against both annotators or by the v1.2 consistency sweep ({len(flip) + len(sweep)} statements)",
                    "html": html_table(flips[["statement_id", "split", "section", "text", "A", "B", "final", "rule", "rationale"]])})
    wl = d.paths.real_dir / "annotation" / "resegment_worklist.jsonl"
    if wl.exists():
        from consulttrace.eda.data import read_jsonl
        w = pd.DataFrame(read_jsonl(wl))
        if len(w):
            out.append({"title": f"Real statements split by segmenter v2 whose parent carried a non-background label ({len(w)} parts awaiting re-adjudication)",
                        "html": html_table(w[["statement_id", "section", "text", "old_label", "old_text"]].head(10))})
    it = d.items[d.items["kept"]] if len(d.items) else pd.DataFrame()
    if len(it):
        it = it.assign(label=it["label"].map(S.label_name))
        nv = it[it["match"] == "near_verbatim"].sort_values("similarity").head(8)
        if len(nv):
            out.append({"title": f"Synthetic items matched only near-verbatim ({int((it['match'] == 'near_verbatim').sum())} kept items): the generator's "
                                 "sentence vs the statement that received the label",
                        "html": html_table(nv[["note_id", "item_id", "label", "item_sentence", "text", "similarity"]].rename(
                            columns={"item_sentence": "sentence announced in <items>", "text": "labelled statement in the note"}),
                            fmt={"similarity": lambda v: f"{v:.0f}"})})
        mn = it[it["missing_numbers"].str.len() > 0].head(6)
        if len(mn):
            out.append({"title": f"Synthetic items whose announced sentence lost a number of the planned content ({int((it['missing_numbers'].str.len() > 0).sum())} kept items)",
                        "html": html_table(mn[["note_id", "item_id", "label", "content", "text", "missing_numbers"]].assign(
                            missing_numbers=mn["missing_numbers"].map(lambda x: ", ".join(x))).rename(
                            columns={"content": "planned content (KB)", "text": "labelled statement in the note",
                                     "missing_numbers": "numbers missing from the announced sentence"}))})
    up = ctx.stats.get("label_quality", {}).get("unplanted_candidates", {}).get("examples", [])
    if up:
        out.append({"title": "Unplanted recommendation-like statements in kept synthetic notes (possible missing positives; the audit decides)",
                    "html": html_table(pd.DataFrame(up)[["note_id", "generator", "section", "text"]])})
    if d.final is not None:
        order = {"dev": 0, "train": 1}
        flips, deleted, retyped = [], [], []
        for nid, r in d.final.items():
            sp = d.scen_by_id.get(nid, {}).get("split", "")
            byidx = {s_["idx"]: s_ for s_ in r.get("statements", [])}
            for x in r.get("audit_item_flips") or []:
                st_ = byidx.get(x.get("idx"))
                if st_ is not None and x.get("intended") == "CRITICAL":
                    flips.append({"note_id": nid, "split": S.split_name(sp), "_o": order.get(sp, 2), "statement": st_["text"],
                                  "label (kept)": "CRITICAL", "auditor says": S.label_name(str(x.get("judged", ""))),
                                  "KB-corrected": "yes" if x.get("kb_correction") else "no"})
            for t in r.get("repaired_deleted_sentences") or []:
                deleted.append({"note_id": nid, "split": S.split_name(sp), "_o": order.get(sp, 2), "deleted sentence": t})
            if r.get("final_status") == "keep":
                for st_ in r.get("statements", []):
                    if st_.get("label_source") == "audit":
                        retyped.append({"note_id": nid, "split": S.split_name(sp), "_o": order.get(sp, 2), "section": st_.get("section", ""),
                                        "statement": st_["text"]})

        def sample(rows, k):
            df = pd.DataFrame(rows)
            if df.empty:
                return df
            df = df.sample(frac=1, random_state=0).sort_values("_o", kind="stable").head(k)
            return df.drop(columns="_o")
        if flips:
            out.append({"title": f"Planted CRITICAL items the cross-family auditor judged non-critical ({len(flips)}; kept and flagged — decision D23; "
                                 "Syn. dev first)", "html": html_table(sample(flips, 10))})
        if deleted:
            out.append({"title": f"Unplanted post-discharge recommendations found by audit B and deleted from the note ({len(deleted)} sentences)",
                        "html": html_table(sample(deleted, 8))})
        if retyped:
            out.append({"title": f"Unplanted statements retyped {S.label_name('INPATIENT_PLAN')} by audit C ({len(retyped)} in kept notes; binary label unchanged)",
                        "html": html_table(sample(retyped, 8))})
    return out


def build(ctx: Ctx) -> dict:
    syn = [synthetic_example(ctx, nid) for nid in _pick_synthetic(ctx)]
    real = [real_example(ctx, nid) for nid in _pick_real(ctx)]
    return {"synthetic": syn, "real": real, "legend": legend_html(), "random_sample": random_sample(ctx), "difficult": difficult(ctx),
            "picked": {"synthetic": [e["note_id"] for e in syn], "real": [e["note_id"] for e in real]}}
