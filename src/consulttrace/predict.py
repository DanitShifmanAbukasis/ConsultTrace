"""Inference example: run the frozen final ConsultTrace systems on any consultation note.

    PYTHONPATH=src .venv/bin/python -m consulttrace.predict NOTE.txt [--system bert|bert_T1|lora|all] \\
        [--threshold final|<float>] [--json OUT.json]
    PYTHONPATH=src .venv/bin/python -m consulttrace.predict - < NOTE.txt                # the note on stdin
    PYTHONPATH=src .venv/bin/python -m consulttrace.predict --statements FILE.jsonl     # pre-segmented statements

Every step is the project's own code, imported (nothing is re-implemented):
  1. statements: consulttrace.segment.segment_note, section headers dropped as in real.resegment; each statement gets its
     section and its previous / next statement as in data.build (the rows every model was trained and scored on);
  2. one score per seed checkpoint: bert_classifier.predict (`[CLS] section | statement [SEP] previous [...] next [SEP]`, the
     run's max_len; MPS if available, else CPU) and lora_qwen.score (the yes/no question in the chat template, P(yes); base
     model + adapter in MLX, scored like the final float32 re-scores: lora_qwen.configure_precision and set_score_dtype,
     batches of 16);
  3. the seeds combined as the final analysis combines them: final_analysis.mean_scores (per-statement mean);
  4. flagged CRITICAL iff the ensemble score >= the frozen threshold, read from results/final/final_analysis.json ->
     systems.<name>.thresholds.real_test_applied (max F2 on the 20 real_dev notes), unless --threshold gives a number.

Systems: the final analysis's entries of the same name; their members are its prediction folders, whose config.json names
the checkpoint (LoRA: the adapter) that produced the stored scores.
  bert     Bio_ClinicalBERT v1, seed ensemble 13-15 (registered: primary comparison P2)
  bert_T1  Bio_ClinicalBERT with label smoothing 0.1, seed ensemble 13-15 (= bert_best, the final BERT variant)
  lora     Qwen2.5-1.5B-Instruct + LoRA v1, seed ensemble 13-15 (registered: P1; = lora_best, the final LoRA variant)
  all      the three (default); a comma list such as bert,lora also works

--statements reads JSON lines in the project's statement format: rows with prev_text and next_text (data/processed/*.jsonl)
are scored as they are; rows without them (data/real/real80_statements.jsonl, or just {"text": ..., "section": ...}) get their
neighbours as in data.build, per note_id in idx (else file) order. Rows of split real_test are refused (test firewall).
--no-text keeps the statement text out of the printout and of the JSON (ids and numbers only), e.g. for MTSamples notes.

The checkpoints are git-ignored (results/checkpoints/); a missing one is reported with the training command that rebuilds it.
stdout: the action-item list of each system and a per-statement table; stderr: progress and timings; --json: every per-seed
score, ensemble score and flag. Example with its expected output: examples/README.md.
"""
from __future__ import annotations

import argparse
import gc
import importlib.util
import json
import logging
import sys
import time
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path

import numpy as np

from consulttrace.data.build import _rows_for_note
from consulttrace.eval.final_analysis import mean_scores
from consulttrace.segment import SEGMENTER_VERSION, segment_note

ROOT = Path(__file__).resolve().parents[2]
ANALYSIS = "results/final/final_analysis.json"
CHECKPOINTS = "results/checkpoints"
SYSTEMS = {"bert": "bert", "bert_T1": "bert", "lora": "lora"}   # final-analysis system -> scorer
THRESHOLD_KEY = "real_test_applied"
TEXT_WIDTH, SECTION_WIDTH = 70, 26
_CMD = "PYTHONPATH=src .venv/bin/python -u -m "
_BERT, _LORA = "consulttrace.models.bert_classifier", "consulttrace.models.lora_qwen"
REBUILD = {  # README §5.1, scripts/run_bert_seeds.sh, scripts/queues/laneA.txt, scripts/run_lora_seeds.sh; LoRA with the v1
             # scoring (--score-dtype bfloat16: "= the v1 run" in the lora_qwen docstring), which leaves the adapter unchanged
    "bioclinicalbert": f"{_BERT} --name bioclinicalbert --epochs 3 --seed 13",
    **{f"bioclinicalbert_s{s}": f"{_BERT} --name bioclinicalbert_s{s} --epochs 3 --seed {s}" for s in (14, 15)},
    **{f"bert_T1ls_v1_s{s}": f"{_BERT} --name bert_T1ls_v1_s{s} --seed {s} --label-smoothing 0.1" for s in (13, 14, 15)},
    "qwen2.5-1.5b_lora": f"{_LORA} --name qwen2.5-1.5b_lora --epochs 1 --seed 13 --score-dtype bfloat16",
    **{f"qwen2.5-1.5b_lora_s{s}": f"{_LORA} --name qwen2.5-1.5b_lora_s{s} --epochs 1 --seed {s} --score-dtype bfloat16"
       for s in (14, 15)},
}
MLX_MISSING = ("the lora system runs on MLX (Apple silicon), which is not available here: install mlx and mlx-lm (versions in "
               "requirements.lock), or choose --system bert,bert_T1")


def log(msg: str) -> None:
    print(msg, file=sys.stderr, flush=True)


def _shown(p: Path) -> str:
    """A path for messages and outputs: relative to the repository, else with ~ for the home folder."""
    p = Path(p)
    try:
        return p.resolve().relative_to(ROOT.resolve()).as_posix()
    except ValueError:
        return str(p).replace(str(Path.home()), "~", 1)


# ---------------------------------------------------------------------------------------------------------------- systems
@dataclass
class Member:
    name: str              # checkpoint folder in results/checkpoints (LoRA: the run that trained the adapter)
    seed: int | None
    prediction_dir: str    # the final analysis's prediction folder of this member (its stored scores)
    path: Path             # BERT: the checkpoint; LoRA: the adapter
    config: dict           # that folder's config.json: how the stored scores were produced


@dataclass
class System:
    name: str
    kind: str
    label: str
    role: str
    members: list[Member]
    threshold: float
    threshold_source: str
    info: dict = field(default_factory=dict)


def parse_systems(spec: str) -> list[str]:
    canon = {k.lower(): k for k in SYSTEMS}
    out = []
    for x in (spec or "").split(","):
        x = x.strip().lower()
        if x == "all":
            out += list(SYSTEMS)
        elif x in canon:
            out.append(canon[x])
        else:
            raise SystemExit(f"--system: unknown system {x!r}; choose from {', '.join(SYSTEMS)} or all")
    return list(dict.fromkeys(out))


def resolve_threshold(spec: str, entry: dict, name: str) -> tuple[float, str]:
    """'final': the frozen threshold of the final analysis (max F2 on real_dev, applied unchanged to real_test); a number
    replaces it."""
    if str(spec).strip().lower() == "final":
        t = (entry.get("thresholds") or {}).get(THRESHOLD_KEY)
        if t is None:
            raise SystemExit(f"{ANALYSIS}: systems.{name}.thresholds.{THRESHOLD_KEY} is missing")
        return float(t), f"systems.{name}.thresholds.{THRESHOLD_KEY} (max F2 on real_dev, frozen)"
    try:
        return float(spec), "--threshold (not the frozen threshold)"
    except ValueError:
        raise SystemExit(f"--threshold: 'final' or a number, not {spec!r}") from None


def _role(fa: dict, name: str) -> str:
    parts = [f"primary comparison {p['id']}" for p in fa.get("primary") or [] if name in (p.get("a"), p.get("b"))]
    parts += [f"final variant {b}, chosen on real_dev" for b, v in (fa.get("variant_choice") or {}).items()
              if v.get("chosen") == name]
    return "; ".join(parts)


def _member(kind: str, pred_dir: str) -> Member:
    p = ROOT / pred_dir / "config.json"
    if not p.exists():
        raise SystemExit(f"{pred_dir}/config.json not found: it names the checkpoint behind the stored scores")
    cfg = json.loads(p.read_text(encoding="utf-8"))
    if kind == "bert":
        name = cfg["name"]
        path = ROOT / CHECKPOINTS / name
    else:  # the float32 re-scores record the adapter they scored (lora_qwen --adapter-from)
        name = (cfg.get("adapter_source") or {}).get("adapter_from") or cfg["name"]
        path = ROOT / CHECKPOINTS / name / "adapter"
    return Member(name, cfg.get("seed"), pred_dir, path, cfg)


def load_systems(names: list[str], threshold: str = "final") -> tuple[list[System], dict]:
    path = ROOT / ANALYSIS
    if not path.exists():
        raise SystemExit(f"{ANALYSIS} not found: the systems and their frozen thresholds come from the final analysis")
    fa = json.loads(path.read_text(encoding="utf-8"))
    if fa.get("mode") != "final":
        log(f"warning: {ANALYSIS} has mode {fa.get('mode')!r}, not 'final'")
    out = []
    for name in names:
        e = (fa.get("systems") or {}).get(name)
        if not e or not e.get("available") or not e.get("prediction_dirs"):
            raise SystemExit(f"{ANALYSIS}: system {name!r} is missing or unavailable")
        thr, src = resolve_threshold(threshold, e, name)
        out.append(System(name, SYSTEMS[name], e.get("label") or name, _role(fa, name),
                          [_member(SYSTEMS[name], d) for d in e["prediction_dirs"]], thr, src))
    return out, fa


def _recorded_time(kind: str, name: str) -> str:
    p = ROOT / "results" / "experiment_logs" / f"{name}.json"
    rec = json.loads(p.read_text(encoding="utf-8")) if p.exists() else {}
    if rec.get("train_minutes"):
        scored = f", then {rec['score_minutes']:.0f} min scoring every split" if rec.get("score_minutes") else ""
        return f"recorded: {rec['train_minutes']:.0f} min of training{scored}; {_shown(p)}"
    if rec.get("minutes"):
        return f"recorded: {rec['minutes']:.0f} min, training and scoring every split; {_shown(p)}"
    return ("no time recorded for this run; README §5.1: 26-60 min per BERT run" if kind == "bert"
            else "no time recorded for this run; README §5.1: about 30 min of training per LoRA seed")


def check_members(systems: list[System]) -> None:
    """Every checkpoint must be present before anything is loaded; a missing one is reported with its training command."""
    missing = []
    for s in systems:
        for m in s.members:
            if s.kind == "bert":
                ok = (m.path / "config.json").exists() and any((m.path / f).exists()
                                                               for f in ("model.safetensors", "pytorch_model.bin"))
            else:
                ok = all((m.path / f).exists() for f in ("adapters.safetensors", "adapter_config.json"))
            if not ok:
                cmd = REBUILD.get(m.name)
                missing.append(f"  {s.name}, seed {m.seed}: {_shown(m.path)}\n"
                               + (f"      {_CMD}{cmd}\n      ({_recorded_time(s.kind, m.name)})" if cmd
                                  else "      (no training command is known for it)"))
    if missing:
        raise SystemExit(
            "missing checkpoints (results/checkpoints/ is git-ignored); each is rebuilt by its training command:\n"
            + "\n".join(missing) + "\nTimes: Apple M5 Max, shared GPU. A retrained model is not bit-identical to the frozen one "
            "(README §7, level 3), and each command also rewrites its results/predictions/<name>/ and <name>@realdev/ "
            "folders (`git checkout -- results/predictions` restores the frozen files).")


# ------------------------------------------------------------------------------------------------------------- statements
def note_rows(text: str, note_id: str) -> list[dict]:
    """A raw note as model input rows. binary / type are placeholders that data.build requires; no scorer reads them."""
    text = text.replace("\r\n", "\n").replace("\r", "\n")
    sts = [s for s in segment_note(text) if not s.is_header]
    rows = _rows_for_note(note_id, [{"idx": s.idx, "text": s.text, "section": s.section, "is_list_item": s.is_list_item,
                                     "binary": 0, "type": None} for s in sts], {"source": "input"})
    for r, s in zip(rows, sts):
        r.update(start=s.start, end=s.end)
    return rows


def statement_rows(rows_in: list[dict], default_note: str) -> list[dict]:
    """--statements: processed rows (with prev_text / next_text) as they are; other rows get data.build's neighbours."""
    if any(not str(r.get("text") or "").strip() for r in rows_in):
        raise SystemExit("--statements: every row needs a non-empty 'text'")
    if any(r.get("split") == "real_test" for r in rows_in):
        raise SystemExit("--statements: real_test rows are refused (test firewall: the test notes are scored once, by the "
                         "registered final analysis)")
    with_context = ["prev_text" in r and "next_text" in r for r in rows_in]
    if all(with_context):
        rows, k = [], {}
        for r in rows_in:
            nid = r.get("note_id") or default_note
            k[nid] = k.get(nid, -1) + 1
            rows.append({**r, "note_id": nid, "statement_id": r.get("statement_id") or f"{nid}#{r.get('idx', k[nid])}",
                         "binary": 0})   # a label placeholder, as in note_rows: the input's labels are never used
    elif not any(with_context):
        notes: dict[str, list] = {}
        for r in rows_in:
            st = notes.setdefault(r.get("note_id") or default_note, [])
            st.append({**r, "idx": r.get("idx", len(st)), "binary": 0, "type": None})
        rows = [row for nid, st in notes.items()
                for row in _rows_for_note(nid, sorted(st, key=lambda s: s["idx"]), {"source": "input"})]
    else:
        raise SystemExit("--statements: either every row has prev_text and next_text, or none has")
    ids = [r["statement_id"] for r in rows]
    if len(set(ids)) != len(ids):
        raise SystemExit("--statements: a statement id appears twice")
    return rows


def _read(src: str) -> str:
    if src == "-":
        return sys.stdin.read()
    try:
        return Path(src).read_text(encoding="utf-8")
    except FileNotFoundError:
        raise SystemExit(f"{src}: file not found") from None


# ---------------------------------------------------------------------------------------------------------------- scoring
def _timed(s: System, load: float, score: float) -> None:
    s.info["load_seconds"] = round(s.info.get("load_seconds", 0.0) + load, 3)
    s.info["score_seconds"] = round(s.info.get("score_seconds", 0.0) + score, 3)


def score_bert(s: System, rows: list[dict], args) -> list[np.ndarray]:
    logging.getLogger("torch.distributed.elastic.multiprocessing.redirects").setLevel(logging.ERROR)  # macOS import notice
    import torch
    from transformers import AutoModelForSequenceClassification, AutoTokenizer

    from consulttrace.models.bert_classifier import predict
    want = getattr(args, "device", "auto")
    device = torch.device(("mps" if torch.backends.mps.is_available() else "cpu") if want == "auto" else want)
    out = []
    for m in s.members:
        t0 = time.perf_counter()
        tok = AutoTokenizer.from_pretrained(m.path)
        model = AutoModelForSequenceClassification.from_pretrained(m.path).to(device)
        t1 = time.perf_counter()
        out.append(predict(model, tok, rows, device, int(m.config.get("max_len") or 160)))
        _timed(s, t1 - t0, time.perf_counter() - t1)
        s.info.update(device=str(device), precision=str(next(model.parameters()).dtype).replace("torch.", ""))
        del model
    return out


def score_lora(s: System, rows: list[dict], args) -> list[np.ndarray]:
    from consulttrace.models import lora_qwen
    dtypes = {m.config.get("score_dtype", "bfloat16") for m in s.members}
    if len(dtypes) != 1:
        raise SystemExit(f"{s.name}: its members were scored in different precisions {sorted(dtypes)}")
    dtype = dtypes.pop()
    precision = lora_qwen.configure_precision(dtype)  # before MLX's first matmul in this process
    try:
        import mlx.core as mx
        from mlx_lm import load
    except ImportError:
        raise SystemExit(MLX_MISSING) from None
    out = []
    for m in s.members:
        base, bs = m.config.get("base"), int(m.config.get("score_batch_size") or 16)
        t0 = time.perf_counter()
        try:
            model, tok = load(base, adapter_path=str(m.path))
        except Exception as e:
            raise SystemExit(f"{s.name}: cannot load {base} with the adapter {_shown(m.path)} ({e}); the base model: "
                             "bash scripts/download_models.sh (revision pinned in configs/model_revisions.yaml)") from None
        model.eval()
        dtypes_at = lora_qwen.set_score_dtype(model, dtype)
        mx.eval(model.parameters())
        t1 = time.perf_counter()
        out.append(lora_qwen.score(model, tok, rows, bs=bs))
        _timed(s, t1 - t0, time.perf_counter() - t1)
        s.info.update(device="MLX", base=base, param_dtypes=dtypes_at,
                      precision=f"{dtype} (MLX_ENABLE_TF32={precision['MLX_ENABLE_TF32']}), batch {bs}")
        del model, tok
        gc.collect()
        mx.clear_cache()
    return out


SCORERS = {"bert": score_bert, "lora": score_lora}


def run(systems: list[System], rows: list[dict], args=None) -> dict:
    """{system: {"members": {member: [score per row]}, "ensemble": [...], "flagged": [...]}}; the seeds are combined with the
    final analysis's own function."""
    ids = [r["statement_id"] for r in rows]
    out = {}
    for s in systems:
        log(f"[{s.name}] scoring {len(rows)} statements with {len(s.members)} checkpoints ...")
        per_member = SCORERS[s.kind](s, rows, args)
        stored_like = [{sid: {"score": float(v)} for sid, v in zip(ids, sc)} for sc in per_member]
        ens = mean_scores(stored_like, [m.name for m in s.members], "input")
        out[s.name] = {"members": {m.name: [float(v) for v in sc] for m, sc in zip(s.members, per_member)},
                       "ensemble": [ens[sid] for sid in ids]}
        out[s.name]["flagged"] = [bool(v >= s.threshold) for v in out[s.name]["ensemble"]]
        log(f"[{s.name}] {s.info.get('device')}: loading {s.info.get('load_seconds', 0):.1f} s, scoring "
            f"{s.info.get('score_seconds', 0):.1f} s; {sum(out[s.name]['flagged'])} flagged")
    return out


# ----------------------------------------------------------------------------------------------------------------- output
def _positions(rows: list[dict]) -> list[int]:
    seen: dict[str, int] = {}
    out = []
    for r in rows:
        seen[r["note_id"]] = seen.get(r["note_id"], 0) + 1
        out.append(seen[r["note_id"]])
    return out


def _cut(t: str, n: int) -> str:
    t = " ".join(str(t).split())
    return t if len(t) <= n else t[:n - 1] + "…"


def _sections(rows: list[dict]) -> str:
    groups: list[list] = []
    for r in rows:
        sec = r.get("section") or "(none)"
        if groups and groups[-1][0] == sec:
            groups[-1][1] += 1
        else:
            groups.append([sec, 1])
    return ", ".join(f"{s} {n}" for s, n in groups)


def report(source: str, rows: list[dict], systems: list[System], results: dict, show_text: bool = True) -> str:
    notes = list(dict.fromkeys(r["note_id"] for r in rows))
    single, pos = len(notes) == 1, _positions(rows)
    by_pos = single and show_text  # else statements are named by their ids

    def ref(i: int) -> str:
        return f"{pos[i]:>3}" if by_pos else rows[i]["statement_id"]

    lines = [f"ConsultTrace inference: the frozen final systems on {source}"]
    lines.append(f"{len(rows)} statements; statements per section, in note order: {_sections(rows)}" if single
                 else f"{len(rows)} statements in {len(notes)} notes: {', '.join(notes)}")
    lines += ["", f"Systems (members and frozen thresholds: {ANALYSIS}; seeds combined by the per-statement mean)"]
    for s in systems:
        lines.append(f"  {s.name:<8} {s.label}" + (f" [{s.role}]" if s.role else ""))
        lines.append(f"  {'':<8} checkpoints: {', '.join(m.name for m in s.members)}" + (" (LoRA adapters)" if s.kind == "lora"
                                                                                             else ""))
        lines.append(f"  {'':<8} device: {s.info.get('device', '?')}" + (f", base {s.info['base']}" if s.info.get("base") else "")
                     + f", {s.info.get('precision', '?')}")
        lines.append(f"  {'':<8} threshold: {s.threshold:.6g} = {s.threshold_source}")
    lines += ["", "Action items: the statements flagged CRITICAL (seed-ensemble score >= threshold), in note order"]
    for s in systems:
        flagged = [i for i, f in enumerate(results[s.name]["flagged"]) if f]
        lines.append(f"  {s.name}: {len(flagged)} of {len(rows)}")
        lines += [f"    {ref(i)}  {rows[i]['text']}" if show_text else f"    {ref(i)}" for i in flagged]
    sw = max([7] + [min(SECTION_WIDTH, len(r.get("section") or "")) for r in rows])
    iw = max(len(ref(i)) for i in range(len(rows)))
    cw = [max(len(s.name), 11) + 3 for s in systems]
    first = f"{'#':>{iw}}" if by_pos else f"{'statement':<{iw}}"
    head = f"  {first}  {'section':<{sw}}  " + "".join(f"{s.name:<{w}}" for s, w in zip(systems, cw))
    lines += ["", "Per-statement scores (seed-ensemble mean; Y = flagged CRITICAL)",
              (head + (f"statement (first {TEXT_WIDTH} characters)" if show_text else "")).rstrip()]
    for i, r in enumerate(rows):
        cells = "".join((f"{results[s.name]['ensemble'][i]:.2e}  " + ("Y" if results[s.name]["flagged"][i] else "-")).ljust(w)
                        for s, w in zip(systems, cw))
        line = f"  {ref(i):<{iw}}  {_cut(r.get('section') or '', sw):<{sw}}  {cells}"
        lines.append((line + (_cut(r["text"], TEXT_WIDTH) if show_text else "")).rstrip())
    return "\n".join(lines)


def payload(source: str, kind: str, rows: list[dict], systems: list[System], results: dict, fa: dict,
            show_text: bool = True) -> dict:
    pos = _positions(rows)
    settings = fa.get("settings") or {}
    stmts = []
    for i, r in enumerate(rows):
        d = {"note_id": r["note_id"], "n": pos[i], "statement_id": r["statement_id"], "section": r.get("section") or ""}
        d.update({k: r[k] for k in ("start", "end") if k in r})
        if show_text:
            d["text"] = r["text"]
        d["scores"] = {s.name: {"ensemble": results[s.name]["ensemble"][i], "flagged": results[s.name]["flagged"][i],
                                "members": {m: v[i] for m, v in results[s.name]["members"].items()}} for s in systems}
        stmts.append(d)
    return {
        "what": "ConsultTrace inference with the frozen final systems (python -m consulttrace.predict)",
        "created": datetime.now().astimezone().isoformat(timespec="seconds"),
        "input": {"source": source, "kind": kind, "segmenter": SEGMENTER_VERSION if kind == "note" else None,
                  "n_notes": len({r["note_id"] for r in rows}), "n_statements": len(rows), "text_included": show_text},
        "analysis": {"file": ANALYSIS, "created": fa.get("created"), "ensemble_rule": settings.get("ensemble_rule"),
                     "threshold_rule": settings.get("threshold_rule")},
        "systems": {s.name: {"label": s.label, "role": s.role, "kind": s.kind, "threshold": s.threshold,
                             "threshold_source": s.threshold_source,
                             "members": [{"name": m.name, "seed": m.seed, "checkpoint": _shown(m.path),
                                          "prediction_dir": m.prediction_dir} for m in s.members],
                             **s.info, "n_flagged": int(sum(results[s.name]["flagged"]))} for s in systems},
        "statements": stmts,
    }


# ------------------------------------------------------------------------------------------------------------------- main
def build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(prog="python -m consulttrace.predict", description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("note", nargs="?", help="the consultation note as plain text (- = stdin)")
    ap.add_argument("--statements", metavar="FILE.jsonl", help="pre-segmented statements, one JSON object per line (- = stdin)")
    ap.add_argument("--system", default="all", help="bert | bert_T1 | lora | all (default), or a comma list")
    ap.add_argument("--threshold", default="final",
                    help=f"final (default: systems.<name>.thresholds.{THRESHOLD_KEY} of {ANALYSIS}) or a number for every system")
    ap.add_argument("--json", metavar="OUT.json", help="also write every per-seed score, ensemble score and flag")
    ap.add_argument("--device", default="auto", choices=("auto", "mps", "cpu", "cuda"),
                    help="BERT device (auto: MPS if available, else CPU); LoRA always runs on MLX")
    ap.add_argument("--no-text", action="store_true", help="ids and numbers only: no statement text in the printout or JSON")
    return ap


def main(argv: list[str] | None = None) -> None:
    a = build_parser().parse_args(argv)
    if (a.note is None) == (a.statements is None):
        raise SystemExit("give a note file (or - for stdin), or --statements FILE.jsonl")
    systems, fa = load_systems(parse_systems(a.system), a.threshold)
    src = a.note if a.note is not None else a.statements
    shown = "<stdin>" if src == "-" else src
    default_note = "stdin" if src == "-" else Path(src).stem
    if a.note is not None:
        kind, rows = "note", note_rows(_read(src), default_note)
    else:
        try:
            lines = [json.loads(line) for line in _read(src).splitlines() if line.strip()]
        except json.JSONDecodeError as e:
            raise SystemExit(f"--statements {shown}: not JSON lines ({e})") from None
        kind, rows = "statements", statement_rows(lines, default_note)
    if not rows:
        raise SystemExit(f"{shown}: no statements found")
    if any(s.kind == "lora" for s in systems) and not all(importlib.util.find_spec(p) for p in ("mlx", "mlx_lm")):
        raise SystemExit(MLX_MISSING)
    check_members(systems)
    results = run(systems, rows, a)
    print(report(shown, rows, systems, results, show_text=not a.no_text))
    if a.json:
        Path(a.json).write_text(json.dumps(payload(shown, kind, rows, systems, results, fa, show_text=not a.no_text), indent=1,
                                           ensure_ascii=False) + "\n", encoding="utf-8")
        log(f"wrote {_shown(Path(a.json))}")


if __name__ == "__main__":
    main()
