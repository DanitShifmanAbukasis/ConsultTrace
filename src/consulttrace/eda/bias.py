"""Objective 7 - Bias and balance: is the dataset representative?"""
from __future__ import annotations

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from consulttrace import kb as kbmod
from consulttrace.eda import style as S
from consulttrace.eda import textfeat as tf
from consulttrace.eda.context import Ctx
from consulttrace.eda.coverage import SPEC_ORDER, SPEC_SHORT
from consulttrace.eda.data import SPLIT_ORDER
from consulttrace.eda.util import Section, pct, ratio, wilson


def _balance(ctx: Ctx) -> dict:
    syn, real = ctx.syn, ctx.real
    out = {"real": {"overall": {"n": int(len(real)), "pos": int(real["binary"].sum()), "share": float(real["binary"].mean())}}}
    for sp, s in real.groupby("split"):
        out["real"][sp] = {"n": int(len(s)), "pos": int(s["binary"].sum()), "share": float(s["binary"].mean())}
    for grp in ("specialty_group", "specialty"):
        out["real"][f"by_{grp}"] = {k: {"n": int(len(s)), "pos": int(s["binary"].sum()), "share": float(s["binary"].mean()),
                                        "notes": int(s["note_id"].nunique())} for k, s in real.groupby(grp)}
    if len(syn):
        out["synthetic"] = {"overall": {"n": int(len(syn)), "pos": int(syn["binary"].sum()), "share": float(syn["binary"].mean())}}
        for col in ("split", "generator", "specialty", "note_format"):
            out["synthetic"][f"by_{col}"] = {k: {"n": int(len(s)), "pos": int(s["binary"].sum()), "share": float(s["binary"].mean())}
                                             for k, s in syn.groupby(col)}
        out["positives_per_note"] = {"synthetic": float(syn.groupby("note_id")["binary"].sum().mean()),
                                     "real": float(real.groupby("note_id")["binary"].sum().mean())}
        out["ratio_synthetic_to_real_share"] = ratio(out["synthetic"]["overall"]["share"], out["real"]["overall"]["share"])
    return out


def _fig_balance(ctx: Ctx, b: dict) -> dict | None:
    if "synthetic" not in b:
        return None
    panels = [("by split", b["synthetic"]["by_split"], [s for s in SPLIT_ORDER if s in b["synthetic"]["by_split"]]),
              ("by generator", b["synthetic"]["by_generator"], [g for g in S.GENERATOR_COLORS if g in b["synthetic"]["by_generator"]]),
              ("by specialty", b["synthetic"]["by_specialty"], [s for s in SPEC_ORDER if s in b["synthetic"]["by_specialty"]])]
    heights = [max(2, len(p[2])) for p in panels] + [max(2, len(b["real"]["by_specialty_group"]))]
    fig, axes = plt.subplots(len(heights), 1, figsize=(12, 1.6 + 0.42 * sum(heights) + 0.5 * len(heights)),
                             gridspec_kw={"height_ratios": heights}, sharex=True)
    r_all = b["real"]["overall"]["share"]
    r_dev = b["real"].get("real_dev", {}).get("share")
    for ax, (ttl, d, keys) in zip(axes, panels):
        y = np.arange(len(keys))[::-1]
        v = [d[k]["share"] for k in keys]
        ci = [wilson(d[k]["pos"], d[k]["n"]) for k in keys]
        ax.hlines(y, [c[0] for c in ci], [c[1] for c in ci], color=S.BORDER_TEAL, lw=5)
        ax.scatter(v, y, color=[S.generator_color(k) if k in S.GENERATOR_COLORS else S.LABEL_COLORS["CRITICAL"] for k in keys], s=70, zorder=3)
        for yi, k, x in zip(y, keys, v):
            ax.text(x, yi + 0.28, f"{100 * x:.1f}%  ({d[k]['pos']:,}/{d[k]['n']:,})", ha="center", fontsize=9.5, color=S.DARK)
        lab = {**SPEC_SHORT, **S.GENERATOR_SHORT, **S.SPLIT_SHORT}
        ax.set_yticks(y, [lab.get(k, k) for k in keys])
        ax.set_ylim(-0.7, len(keys) - 0.2)
        ax.set_title(f"Synthetic, {ttl}", fontsize=12)
    ax = axes[-1]
    rg = b["real"]["by_specialty_group"]
    keys = [k for k in ("core", "heldout", "other") if k in rg]
    y = np.arange(len(keys))[::-1]
    v = [rg[k]["share"] for k in keys]
    ci = [wilson(rg[k]["pos"], rg[k]["n"]) for k in keys]
    ax.hlines(y, [c[0] for c in ci], [c[1] for c in ci], color=S.BORDER, lw=5)
    ax.scatter(v, y, color=S.NAVY, s=70, zorder=3)
    for yi, k, x in zip(y, keys, v):
        ax.text(x, yi + 0.28, f"{100 * x:.1f}%  ({rg[k]['pos']}/{rg[k]['n']:,}, {rg[k]['notes']} notes)", ha="center", fontsize=9.5, color=S.DARK)
    ax.set_yticks(y, [f"real · {k} specialties" for k in keys])
    ax.set_ylim(-0.7, len(keys) - 0.2)
    ax.set_title("Real (80 notes, descriptive), by specialty group", fontsize=12)
    for a in axes:
        a.axvline(r_all, color=S.NAVY, ls="--", lw=1.3)
        if r_dev is not None:
            a.axvline(r_dev, color=S.SLATE, ls=":", lw=1.3)
    axes[0].text(r_all, axes[0].get_ylim()[1], f" real overall {100 * r_all:.1f}%", color=S.NAVY, fontsize=10, va="bottom", ha="left")
    if r_dev is not None:
        axes[0].text(r_dev, axes[0].get_ylim()[1], f"real dev {100 * r_dev:.1f}% ", color=S.SLATE, fontsize=10, va="bottom", ha="right")
    axes[-1].xaxis.set_major_formatter(plt.FuncFormatter(lambda v, _: f"{100 * v:.0f}%"))
    axes[-1].set_xlabel("share of statements that are CRITICAL (95% Wilson interval)")
    xs = b["synthetic"]["overall"]["share"]
    axes[-1].set_xlim(0, max(xs * 1.6, 0.05))
    title = (f"Synthetic notes are {b['ratio_synthetic_to_real_share']:.1f}× richer in positives: {pct(xs, 1)} of statements are CRITICAL vs "
             f"{pct(r_all, 1)} in real notes ({b['positives_per_note']['synthetic']:.1f} vs {b['positives_per_note']['real']:.1f} per note)")
    S.titled(fig, title, "Class balance (CRITICAL share) per split, generator and specialty for kept synthetic notes; real notes for reference.")
    return ctx.reg.save(fig, "07_class_balance", title, "CRITICAL share per split / generator / specialty (synthetic) vs real notes.", "bias_balance")


def _mix(ctx: Ctx) -> tuple[pd.DataFrame, pd.DataFrame, dict]:
    syn, real = ctx.syn, ctx.real
    rows = {}
    if len(syn):
        rows["synthetic · kept (all statements)"] = syn["type"].value_counts(normalize=True)
        rows["synthetic · planted items only"] = syn.loc[syn["planted"], "type"].value_counts(normalize=True)
    rows["real · 80 notes (descriptive)"] = real["type"].value_counts(normalize=True)
    rows["real · dev"] = real.loc[real["split"] == "real_dev", "type"].value_counts(normalize=True)
    mix = pd.DataFrame(rows).T.reindex(columns=S.LABEL_ORDER).fillna(0)
    counts = {"synthetic": syn["type"].value_counts().to_dict() if len(syn) else {}, "real": real["type"].value_counts().to_dict(),
              "real_dev": real.loc[real["split"] == "real_dev", "type"].value_counts().to_dict()}
    ip_ratio = {k: ratio(v.get("INPATIENT_PLAN", 0), v.get("CRITICAL", 0)) for k, v in counts.items()}
    kbs = kbmod.load_all()
    kb_sub = pd.Series([c["type"] for k in kbs.values() for a in k["archetypes"] for c in a["critical"]]).value_counts(normalize=True)
    srows = {"knowledge base (all candidates)": kb_sub}
    it = ctx.d.scen_items
    srows["planned scenarios"] = it.loc[it["label"] == "CRITICAL", "type"].value_counts(normalize=True)
    if len(syn):
        srows["synthetic · kept"] = syn.loc[syn["binary"] == 1, "subtype"].value_counts(normalize=True)
    srows["real · 80 notes (descriptive)"] = real.loc[real["binary"] == 1, "subtype"].value_counts(normalize=True)
    srows["real · dev"] = real.loc[(real["binary"] == 1) & (real["split"] == "real_dev"), "subtype"].value_counts(normalize=True)
    sub = pd.DataFrame(srows).T.reindex(columns=S.CRITICAL_SUBTYPES).fillna(0)
    return mix, sub, {"type_counts": counts, "inpatient_plan_per_critical": ip_ratio,
                      "subtype_counts": {"synthetic": syn.loc[syn["binary"] == 1, "subtype"].value_counts().to_dict() if len(syn) else {},
                                         "real": real.loc[real["binary"] == 1, "subtype"].value_counts().to_dict()}}


def _stack(ax, df: pd.DataFrame, colors: dict, ns: dict | None = None, min_lab: float = 0.045) -> None:
    rows = list(df.index)
    y = np.arange(len(rows))[::-1]
    left = np.zeros(len(rows))
    for c in df.columns:
        v = df[c].to_numpy()
        ax.barh(y, v, left=left, color=colors[c], height=0.62, edgecolor="white", lw=0.8, label=S.label_name(c))
        for yi, (x, l0) in enumerate(zip(v, left)):
            if x >= min_lab:
                ax.text(l0 + x / 2, y[yi], f"{100 * x:.0f}%", ha="center", va="center", fontsize=10, color=S.text_color_for(colors[c]))
        left += v
    ax.set_yticks(y, [f"{r}" + (f"\n(n={ns[r]:,})" if ns and r in ns else "") for r in rows])
    ax.set_xlim(0, 1)
    ax.xaxis.set_major_formatter(plt.FuncFormatter(lambda v, _: f"{100 * v:.0f}%"))


def _fig_mix(ctx: Ctx, mix: pd.DataFrame, info: dict) -> dict:
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(14, 4.9), gridspec_kw={"width_ratios": [1.6, 1]})
    syn, real = ctx.syn, ctx.real
    ns = {"synthetic · kept (all statements)": len(syn), "synthetic · planted items only": int(syn["planted"].sum()) if len(syn) else 0,
          "real · 80 notes (descriptive)": len(real), "real · dev": int((real["split"] == "real_dev").sum())}
    _stack(a1, mix, S.LABEL_COLORS, ns)
    a1.legend(loc="upper center", bbox_to_anchor=(0.5, -0.1), ncols=6, fontsize=10)
    a1.set_title("Statement label mix")
    nonoth = mix.drop(columns="OTHER")
    nonoth = nonoth.div(nonoth.sum(axis=1), axis=0)
    _stack(a2, nonoth, S.LABEL_COLORS)
    a2.set_yticklabels([])
    a2.set_title("Excluding OTHER")
    ipr = info["inpatient_plan_per_critical"]
    title = (f"Real notes have {ipr['real']:.2f} IN-HOSPITAL PLAN statements per CRITICAL one; synthetic notes have {ipr['synthetic']:.2f} — "
             "the hardest look-alike is under-represented" if ipr.get("synthetic", 0) < ipr["real"] * 0.8 else
             f"IN-HOSPITAL PLAN per CRITICAL: real {ipr['real']:.2f}, synthetic {ipr.get('synthetic', float('nan')):.2f}")
    S.titled(fig, title, "Six-way label distribution of statements (synthetic: kept notes; unplanted statements are OTHER or HISTORY by section rule).")
    return ctx.reg.save(fig, "07_label_mix", title, "Six-way label mix (and mix without OTHER) synthetic vs real, with the IN-HOSPITAL PLAN : CRITICAL ratio.",
                        "bias_balance")


def _fig_subtypes(ctx: Ctx, sub: pd.DataFrame, info: dict) -> dict:
    fig, ax = plt.subplots(figsize=(13, 4.6))
    ns = {"real · 80 notes (descriptive)": int((ctx.real["binary"] == 1).sum()),
          "real · dev": int(((ctx.real["binary"] == 1) & (ctx.real["split"] == "real_dev")).sum()),
          "synthetic · kept": int((ctx.syn["binary"] == 1).sum()) if len(ctx.syn) else 0,
          "planned scenarios": int((ctx.d.scen_items["label"] == "CRITICAL").sum())}
    _stack(ax, sub, S.SUBTYPE_COLORS, ns)
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.12), ncols=6, fontsize=10)
    r = sub.loc["real · 80 notes (descriptive)"]
    s_ = sub.loc["synthetic · kept"] if "synthetic · kept" in sub.index else sub.loc["planned scenarios"]
    top = r.idxmax()
    title = (f"{top.replace('_', ' ')} is {pct(r[top], 0)} of real CRITICAL statements but {pct(s_[top], 0)} of synthetic ones; "
             f"the synthetic mix is near-uniform by design")
    S.titled(fig, title, "CRITICAL subtype mix: knowledge-base candidates → planned scenarios → kept synthetic statements vs real notes.")
    return ctx.reg.save(fig, "07_subtype_mix", title, "Critical-subtype distribution from KB to kept synthetic data vs real notes.", "bias_balance")


def _demographics(ctx: Ctx) -> dict:
    sc = ctx.d.scen
    kept = sc[sc["scenario_id"].isin(ctx.d.kept_ids)]
    real = [tf.age_sex(t) for t in ctx.d.real_notes["text"]]
    ra = pd.Series([a for a, _ in real], dtype=float)
    rs = pd.Series([s for _, s in real])
    return {"synthetic_planned_age": sc["age"].describe().to_dict(), "synthetic_kept_age": kept["age"].describe().to_dict() if len(kept) else {},
            "synthetic_planned_sex": sc["sex"].value_counts(normalize=True).to_dict(),
            "synthetic_kept_sex": kept["sex"].value_counts(normalize=True).to_dict() if len(kept) else {},
            "real_age": ra.describe().to_dict(), "real_age_missing": int(ra.isna().sum()),
            "real_sex": rs.value_counts(normalize=True, dropna=False).rename(index={None: "not stated"}).to_dict(),
            "_ages": {"planned": sc["age"].tolist(), "kept": kept["age"].tolist(), "real": ra.dropna().tolist()},
            "_sex": {"planned": sc["sex"].tolist(), "kept": kept["sex"].tolist(), "real": [x or "not stated" for x in rs]}}


def _fig_demo(ctx: Ctx, dm: dict) -> dict:
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(13, 4.4), gridspec_kw={"width_ratios": [1.6, 1]})
    bins = np.arange(15, 101, 5)
    a1.hist(dm["_ages"]["planned"], bins=bins, density=True, histtype="stepfilled", color=S.PANEL_TEAL, ec=S.BORDER_TEAL, label="synthetic · planned")
    if dm["_ages"]["kept"]:
        a1.hist(dm["_ages"]["kept"], bins=bins, density=True, histtype="step", lw=2.2, color=S.TEAL, label="synthetic · kept")
    a1.hist(dm["_ages"]["real"], bins=bins, density=True, histtype="step", lw=2.2, color=S.NAVY, label=f"real · 80 notes (age found in {len(dm['_ages']['real'])})")
    a1.set_xlabel("patient age (years)")
    a1.set_ylabel("density")
    a1.legend(fontsize=10)
    a1.set_title("Age")
    cats = ["female", "male", "not stated"]
    groups = [("synthetic · planned", dm["_sex"]["planned"], S.BORDER_TEAL), ("synthetic · kept", dm["_sex"]["kept"], S.TEAL), ("real · 80", dm["_sex"]["real"], S.NAVY)]
    w = 0.26
    for j, (lab, vals, col) in enumerate(groups):
        if not vals:
            continue
        s = pd.Series(vals).value_counts(normalize=True).reindex(cats).fillna(0)
        bars = a2.bar(np.arange(len(cats)) + (j - 1) * w, s.to_numpy(), w * 0.92, color=col, label=lab)
        S.bar_labels(a2, bars, [f"{100 * v:.0f}%" for v in s.to_numpy()], fontsize=9.5)
    a2.set_xticks(range(len(cats)), cats)
    a2.set_ylim(0, 0.8)
    a2.yaxis.set_major_formatter(plt.FuncFormatter(lambda v, _: f"{100 * v:.0f}%"))
    a2.legend(fontsize=10)
    a2.set_title("Sex")
    sm, rm = np.median(dm["_ages"]["kept"] or dm["_ages"]["planned"]), np.median(dm["_ages"]["real"]) if dm["_ages"]["real"] else float("nan")
    age_txt = (f"Synthetic and real patients have a similar age (median {sm:.0f} vs {rm:.0f})" if abs(sm - rm) <= 5 else
               f"Synthetic patients are {'older' if sm > rm else 'younger'} than real ones (median age {sm:.0f} vs {rm:.0f})")
    fs = pd.Series(dm["_sex"]["planned"]).value_counts(normalize=True)
    title = age_txt + ("; sex is balanced on both sides" if abs(fs.get("female", 0) - 0.5) <= 0.1 else f"; synthetic female share {pct(fs.get('female', 0), 0)}")
    S.titled(fig, title, "Synthetic age/sex come from the archetype age ranges; real age/sex extracted from the note text by regex ('NN-year-old', pronouns).")
    return ctx.reg.save(fig, "07_demographics", title, "Age and sex distribution of synthetic scenarios vs real notes (regex-extracted).", "bias_balance")


def _fig_real_specialty(ctx: Ctx) -> tuple[dict, dict]:
    rn = ctx.d.real_notes
    cnt = rn.groupby(["specialty", "split"]).size().unstack(fill_value=0)
    cnt["total"] = cnt.sum(axis=1)
    cnt = cnt.sort_values("total", ascending=True)
    grp = rn.groupby("specialty")["specialty_group"].first()
    planned = ctx.d.scen.groupby("specialty").size()
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(13.5, 6.2), gridspec_kw={"width_ratios": [1.5, 1]})
    y = np.arange(len(cnt))
    gcol = {"core": S.NAVY, "heldout": S.TEAL, "other": S.GREY}
    dev = cnt.get("real_dev", pd.Series(0, index=cnt.index)).to_numpy()
    test = cnt.get("real_test", pd.Series(0, index=cnt.index)).to_numpy()
    cols = [gcol[grp[s]] for s in cnt.index]
    a1.barh(y, dev, color=cols, height=0.7, alpha=0.5)
    a1.barh(y, test, left=dev, color=cols, height=0.7)
    for yi, (dv, tv) in enumerate(zip(dev, test)):
        a1.text(dv + tv + 0.2, yi, f"{dv + tv}  ({dv} dev / {tv} test)", va="center", fontsize=10, color=S.DARK)
    a1.set_yticks(y, [s.replace("other:", "").replace("_", " ") + ("*" if grp[s] == "heldout" else "") for s in cnt.index], fontsize=10.5)
    a1.set_xlim(0, cnt["total"].max() * 1.6)
    a1.set_xlabel("real notes (light part = dev, dark part = test)")
    for g, c in gcol.items():
        a1.plot([], [], "s", color=c, markersize=9, label=f"{g} specialties")
    a1.legend(loc="lower right", fontsize=10)
    a1.set_title("Real notes per consulting specialty")
    specs = [s for s in SPEC_ORDER if s in planned.index]
    real_share = rn["specialty"].value_counts(normalize=True).reindex(specs).fillna(0)
    syn_share = (planned / planned.sum()).reindex(specs).fillna(0)
    yy = np.arange(len(specs))[::-1]
    a2.barh(yy + 0.19, syn_share.to_numpy(), 0.36, color=S.TEAL, label="synthetic plan")
    a2.barh(yy - 0.19, real_share.to_numpy(), 0.36, color=S.NAVY, label="real 80")
    a2.set_yticks(yy, [SPEC_SHORT[s] for s in specs])
    a2.xaxis.set_major_locator(plt.MultipleLocator(0.05))
    a2.xaxis.set_major_formatter(plt.FuncFormatter(lambda v, _: f"{100 * v:.0f}%"))
    a2.legend(loc="upper center", bbox_to_anchor=(0.5, -0.1), ncols=2, fontsize=10)
    a2.set_title("Share of notes per specialty")
    top = cnt["total"].sort_values(ascending=False)
    small = [s for s in top.index if top[s] <= 2 and grp[s] == "core"]
    title = (f"The real set is skewed: " + ", ".join(f"{s.replace('other:', '').replace('_', ' ')} {int(top[s])}" for s in top.index[:3])
             + (" … but " + ", ".join(f"{s.replace('_', ' ')} {int(top[s])}" for s in small) if small else "")
             + f"; {int((grp[cnt.index] == 'other').sum())} specialties are outside the synthetic design")
    S.titled(fig, title, "Real notes per consulting specialty and split (* held-out specialties); right: specialty shares, synthetic plan vs real.")
    rec = ctx.reg.save(fig, "07_real_specialty_skew", title, "Real notes per consulting specialty (dev/test) and specialty shares vs the synthetic plan.", "bias_balance")
    return rec, {"real_by_specialty": cnt.drop(columns="total").to_dict(orient="index"), "real_by_group": rn["specialty_group"].value_counts().to_dict(),
                 "synthetic_planned_share": syn_share.to_dict(), "real_share": real_share.to_dict()}


def run(ctx: Ctx) -> Section:
    sec = Section("bias_balance", 7, "Bias and balance", "Is the dataset representative?")
    st = {}
    b = _balance(ctx)
    st["class_balance"] = b
    mix, sub, info = _mix(ctx)
    st["label_mix"] = mix.to_dict(orient="index")
    st["subtype_mix"] = sub.to_dict(orient="index")
    st.update(info)
    dm = _demographics(ctx)
    st["demographics"] = {k: v for k, v in dm.items() if not k.startswith("_")}
    figs = [_fig_balance(ctx, b), _fig_mix(ctx, mix, info), _fig_subtypes(ctx, sub, info), _fig_demo(ctx, dm)]
    f, st["specialty"] = _fig_real_specialty(ctx)
    figs.append(f)
    ctx.stats["bias_balance"] = st
    sec.figures = [f for f in figs if f]
    sec.checked = ["Class balance (CRITICAL share of statements) per split, generator and specialty vs real notes (overall, dev, test).",
                   "Six-way label mix and the IN-HOSPITAL PLAN : CRITICAL ratio, synthetic vs real.",
                   "Critical-subtype mix from knowledge base → planned → kept vs real.",
                   "Age and sex of synthetic scenarios vs real notes (regex-extracted); real-set specialty skew vs the synthetic specialty plan."]
    r = b["real"]
    res = [f"Real: {r['overall']['pos']}/{r['overall']['n']:,} statements CRITICAL ({pct(r['overall']['share'], 1)}); dev "
           f"{r.get('real_dev', {}).get('pos')}/{r.get('real_dev', {}).get('n')} ({pct(r.get('real_dev', {}).get('share'), 1)}), test "
           f"{r.get('real_test', {}).get('pos')}/{r.get('real_test', {}).get('n')} ({pct(r.get('real_test', {}).get('share'), 1)}; descriptive)."]
    if "synthetic" in b:
        s_ = b["synthetic"]
        res.append(f"Synthetic (kept): {s_['overall']['pos']:,}/{s_['overall']['n']:,} CRITICAL ({pct(s_['overall']['share'], 1)}), "
                   f"{b['ratio_synthetic_to_real_share']:.1f}× the real rate; by split " + ", ".join(f"{S.split_name(k)} {pct(s_['by_split'][k]['share'], 1)}" for k in SPLIT_ORDER if k in s_["by_split"])
                   + "; by generator " + ", ".join(f"{S.GENERATOR_SHORT.get(k, k)} {pct(v['share'], 1)}" for k, v in s_["by_generator"].items()) + ".")
    tc = info["type_counts"]
    res.append(f"Label counts real: " + ", ".join(f"{S.label_name(k)} {tc['real'].get(k, 0):,}" for k in S.LABEL_ORDER) + "; synthetic: " +
               ", ".join(f"{S.label_name(k)} {tc['synthetic'].get(k, 0):,}" for k in S.LABEL_ORDER) + ".")
    ipr = info["inpatient_plan_per_critical"]
    res.append(f"IN-HOSPITAL PLAN per CRITICAL: real {ipr['real']:.2f} (dev {ipr['real_dev']:.2f}), synthetic {ipr.get('synthetic', float('nan')):.2f}.")
    sc = info["subtype_counts"]
    res.append("CRITICAL subtypes real: " + ", ".join(f"{k} {v}" for k, v in sorted(sc["real"].items(), key=lambda x: -x[1])) +
               "; synthetic: " + ", ".join(f"{k} {v}" for k, v in sorted(sc["synthetic"].items(), key=lambda x: -x[1])) + ".")
    ds = st["demographics"]
    res.append(f"Age median synthetic (kept) {ds['synthetic_kept_age'].get('50%', float('nan')):.0f}, real {ds['real_age'].get('50%', float('nan')):.0f} "
               f"(real age not found in {ds['real_age_missing']} notes); female share synthetic {pct(ds['synthetic_planned_sex'].get('female'), 0)}, real "
               f"{pct(ds['real_sex'].get('female'), 0)}.")
    spc = st["specialty"]
    res.append("Real notes by specialty group: " + ", ".join(f"{k} {v}" for k, v in spc["real_by_group"].items()) + ".")
    sec.results = res
    interp = []
    if "synthetic" in b:
        rsp = ctx.stats.get("realism", {}).get("statements_per_note", {})
        interp.append(f"Synthetic notes are {b['ratio_synthetic_to_real_share']:.1f}× richer in positives than real ones because each scenario plants 2–4 "
                      f"critical items into a ~{rsp.get('synthetic', {}).get('median', float('nan')):.0f}-statement note, while real notes have "
                      f"~{b['positives_per_note']['real']:.1f} positives among ~{rsp.get('real (80 annotated)', {}).get('median', float('nan')):.0f} statements. "
                      "A classifier calibrated on synthetic data will over-predict CRITICAL on real notes (prior shift): precision on real data "
                      "will be lower at the same threshold.")
    if ipr.get("synthetic") is not None:
        interp.append(f"IN-HOSPITAL PLAN — the look-alike that most resembles a critical recommendation — is {'rarer' if ipr['synthetic'] < ipr['real'] else 'as common'} "
                      f"relative to CRITICAL in synthetic data ({ipr['synthetic']:.2f} vs {ipr['real']:.2f} per CRITICAL). Its false-positive rate is the "
                      "number to watch on real data.")
    r_sub, s_sub = sub.loc["real · 80 notes (descriptive)"], (sub.loc["synthetic · kept"] if "synthetic · kept" in sub.index else None)
    if s_sub is not None:
        interp.append(f"The synthetic subtype mix is near-uniform by design (the sampler prefers distinct subtypes per note), whereas real positives are "
                      f"dominated by {r_sub.idxmax().replace('_', ' ')} ({pct(r_sub.max(), 0)}) and MONITORING is almost absent "
                      f"({pct(r_sub.get('MONITORING', 0), 1)}). Per-subtype recall on real data will be noisy for the rare subtypes.")
    rn = ctx.d.real_notes
    vc = rn["specialty"].value_counts()
    small_core = [f"{s.replace('_', ' ')} {int(vc[s])}" for s in SPEC_ORDER[:6] if vc.get(s, 0) <= 2]
    interp.append(f"The real set is small and skewed ({', '.join(f'{k.replace(chr(95), chr(32))} {v}' for k, v in vc.head(3).items())} notes"
                  + (f"; core specialties with ≤2 notes: {', '.join(small_core)}" if small_core else "") +
                  "), so per-specialty claims on real data are not supportable; results are reported by specialty group (core / held-out / other).")
    sec.interpretation = interp
    sec.learned = [f"Class balance differs {b.get('ratio_synthetic_to_real_share', float('nan')):.1f}× between synthetic training data and real "
                   "test data, and the hardest distractor type is relatively rarer in synthetic data." if "synthetic" in b else
                   "Real data: 3% positives; synthetic balance pending."]
    sec.changed = ["Decision: report PR-AUC and recall at a fixed precision in addition to F1, and choose decision thresholds on real dev (not "
                   "synthetic dev) to absorb the prior shift; class-weighted loss for training.",
                   "Decision: report false positives by type and per specialty group; no per-specialty conclusions on real data.",
                   "Follow-up for generation v2 (if time allows): raise the IN-HOSPITAL PLAN share among distractors and add more MED_START items to "
                   "approach the real mix; measure on real dev only."]
    return sec
