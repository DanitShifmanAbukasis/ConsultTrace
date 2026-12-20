"""Latency and cost of the final systems on the real_dev notes (local hardware, $0 API).

Protocol, per system: load the model(s) (timed: load_seconds); the prompted LLMs then prefill the system prompt that
every note shares once (setup_seconds; the prefix cache of gen/llm.py, as in the runs); one warm-up note (untimed); then
the other notes one at a time, as a deployed tool would see them: all statements of one note per call for the trained
scorers, one note per generate call for the LLMs (greedy, the runs' token caps). Reported: wall time of the timed notes,
seconds per note, statements per second, peak memory (MLX: mx.get_peak_memory over load and inference; PyTorch MPS: the
largest torch.mps.driver_allocated_memory sampled after loading and after every note), weights on disk (Hugging Face cache
snapshot at the pinned revision, checkpoint or adapter files), load time, hardware and software. Every system runs in its
own subprocess (clean memory peaks). The outputs hold no note text and no prediction; every system sees the same notes
(the real-dev-shot system's two example notes included: nothing is kept, so nothing can be evaluated). Seed ensembles
(`*_ens`) keep their three members loaded and average their scores, as the registered final systems do.

The GPU is shared: other jobs inflate the times, so the load averages at the start and end of every system are recorded.
Only real_dev or synthetic notes are accepted (test firewall).

Usage (GPU queue; roughly 20-40 minutes, most of it the two large LLMs):
    PYTHONPATH=src .venv/bin/python -m consulttrace.eval.latency --notes real_dev \
        --systems bioclinicalbert bioclinicalbert_ens qwen2.5-1.5b_lora qwen2.5-1.5b_lora_ens qwen2.5-1.5b_yesno_zero \
                  llm_llama70b_zero llm_gptoss120b_zero llm_llama70b_realdevshot \
        --shot-labels data/processed/real_statements_panel_dev.jsonl
Writes results/final/latency.json and results/final/latency.md (--out-dir to change).
"""
from __future__ import annotations

import argparse
import collections
import gc
import importlib.metadata as md
import json
import os
import platform
import resource
import statistics
import subprocess
import sys
import time
from datetime import datetime
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[3]
CKPT = ROOT / "results" / "checkpoints"
DATA = ROOT / "data" / "processed" / "real_statements_silver.jsonl"
OUT = ROOT / "results" / "final"
MARK = "LATENCY_RESULT_JSON "
COST = "local hardware, $0 API"
WEIGHT_SUFFIXES = (".safetensors", ".bin", ".npz", ".gguf", ".pt")
GIB = 1024 ** 3

SYSTEMS = {
    "bioclinicalbert": {"kind": "bert", "checkpoints": ["bioclinicalbert"],
                        "description": "Bio_ClinicalBERT fine-tuned on synthetic notes, seed 13"},
    "bioclinicalbert_ens": {"kind": "bert", "checkpoints": ["bioclinicalbert", "bioclinicalbert_s14", "bioclinicalbert_s15"],
                            "description": "Bio_ClinicalBERT seed ensemble 13-15 (registered final system)"},
    "qwen2.5-1.5b_lora": {"kind": "lora", "adapters": ["qwen2.5-1.5b_lora"],
                          "description": "Qwen2.5-1.5B + LoRA, yes/no score, seed 13"},
    "qwen2.5-1.5b_lora_ens": {"kind": "lora", "adapters": ["qwen2.5-1.5b_lora", "qwen2.5-1.5b_lora_s14", "qwen2.5-1.5b_lora_s15"],
                              "description": "Qwen2.5-1.5B + LoRA seed ensemble 13-15 (registered final system)"},
    "qwen2.5-1.5b_yesno_zero": {"kind": "lora", "adapters": [None],
                                "description": "the same Qwen2.5-1.5B yes/no score without training (matched zero-shot twin)"},
    "llm_llama70b_zero": {"kind": "llm", "model": "llama-3.3-70b", "mode": "zero",
                          "description": "Llama-3.3-70B prompted zero-shot"},
    "llm_gptoss120b_zero": {"kind": "llm", "model": "gpt-oss-120b", "mode": "zero",
                            "description": "gpt-oss-120b prompted zero-shot (reasoning effort low)"},
    "llm_llama70b_realdevshot": {"kind": "llm", "model": "llama-3.3-70b", "mode": "realdev_shot",
                                 "description": "Llama-3.3-70B with two real_dev notes as worked examples"},
    "llm_qwen2.5-1.5b_zero": {"kind": "llm", "model": "qwen2.5-1.5b", "mode": "zero",
                              "description": "Qwen2.5-1.5B prompted zero-shot (JSON list)"},
}


def shown(p) -> str:
    p = Path(p)
    if p.is_absolute() and p.resolve().is_relative_to(ROOT):
        return str(p.resolve().relative_to(ROOT))
    return str(p).replace(str(Path.home()), "~", 1)


def generators() -> dict:
    return yaml.safe_load(open(ROOT / "configs" / "models.yaml"))["generators"]


def pinned_revisions() -> dict:
    p = ROOT / "configs" / "model_revisions.yaml"
    return (yaml.safe_load(open(p)) or {}) if p.exists() else {}


def load_notes(split: str, data: Path = DATA, max_notes: int = 0) -> list[tuple[str, list[dict]]]:
    """(note_id, statements in file order) of one split, sorted by note id; never real_test."""
    if not split or (split.startswith("real_") and split != "real_dev"):
        raise SystemExit(f"--notes {split!r}: latency is measured on real_dev or synthetic notes only (test firewall)")
    by = collections.defaultdict(list)
    with open(data, encoding="utf-8") as fh:
        for line in fh:
            r = json.loads(line)
            if r["split"] == split:
                by[r["note_id"]].append({k: r.get(k) for k in ("statement_id", "section", "text", "prev_text", "next_text")})
    notes = sorted(by.items())
    if not notes:
        raise SystemExit(f"no {split} notes in {shown(data)}")
    return notes[:max_notes] if max_notes else notes


def weights_on_disk(folder: Path, only: tuple[str, ...] | None = None) -> dict:
    """Bytes of the weight files in a folder (symlinks of the HF cache are followed to their blobs)."""
    files = {f.name: f.stat().st_size for f in sorted(Path(folder).rglob("*"))
             if f.is_file() and f.suffix in WEIGHT_SUFFIXES and (only is None or f.name in only)}
    return {"path": shown(folder), "bytes": sum(files.values()), "files": files}


def hf_snapshot(repo: str) -> Path | None:
    """Local snapshot folder of a repo at its pinned revision (configs/model_revisions.yaml), without network."""
    try:
        from huggingface_hub import snapshot_download
        return Path(snapshot_download(repo, revision=pinned_revisions().get(repo), local_files_only=True))
    except Exception:
        return None


def mlx_memory() -> dict:
    import mlx.core as mx
    peak = getattr(mx, "get_peak_memory", None) or mx.metal.get_peak_memory
    active = getattr(mx, "get_active_memory", None) or mx.metal.get_active_memory
    return {"peak": int(peak()), "active": int(active())}


def mlx_reset_peak() -> None:
    import mlx.core as mx
    (getattr(mx, "reset_peak_memory", None) or mx.metal.reset_peak_memory)()


class Runner:
    """One system: load(), prepare(notes) (one-off setup), run_note(statements) -> optional per-note stats, memory(),
    describe() (device, precision, components, weights on disk)."""
    kind = "?"

    def __init__(self, name: str, spec: dict, args=None):
        self.name, self.spec, self.args = name, spec, args

    def load(self) -> None:
        raise NotImplementedError

    def prepare(self, notes: list[tuple[str, list[dict]]]) -> None:
        pass

    def run_note(self, rows: list[dict]) -> dict | None:
        raise NotImplementedError

    def memory(self) -> dict:
        return {}

    def describe(self) -> dict:
        return {}


class BertRunner(Runner):
    kind = "bert"

    def load(self) -> None:
        import torch
        from transformers import AutoModelForSequenceClassification, AutoTokenizer
        self.torch = torch
        self.device = torch.device("mps" if torch.backends.mps.is_available() else "cpu")
        self.dirs = [CKPT / c for c in self.spec["checkpoints"]]
        missing = [shown(d) for d in self.dirs if not (d / "config.json").exists()]
        if missing:
            raise SystemExit(f"{self.name}: no checkpoint in {missing}")
        cfg_p = ROOT / "results" / "predictions" / self.spec["checkpoints"][0] / "config.json"
        self.max_len = (json.loads(cfg_p.read_text()).get("max_len") if cfg_p.exists() else None) or 160
        self.tok = AutoTokenizer.from_pretrained(self.dirs[0])
        self.models = [AutoModelForSequenceClassification.from_pretrained(d).to(self.device).eval() for d in self.dirs]
        self.mps_max = 0
        self._sample()

    def _sample(self) -> None:
        if self.device.type == "mps":
            self.torch.mps.synchronize()
            self.mps_max = max(self.mps_max, int(self.torch.mps.driver_allocated_memory()))

    def run_note(self, rows: list[dict]) -> None:
        import numpy as np
        from consulttrace.models.bert_classifier import predict
        stmts = [{"section": r.get("section"), "text": r["text"], "prev_text": r.get("prev_text") or "",
                  "next_text": r.get("next_text") or "", "binary": 0} for r in rows]
        np.mean([predict(m, self.tok, stmts, self.device, self.max_len) for m in self.models], axis=0)
        self._sample()

    def memory(self) -> dict:
        return {"peak_bytes": self.mps_max if self.device.type == "mps" else None,
                "peak_source": "torch.mps.driver_allocated_memory, max over samples after loading and after every note"
                if self.device.type == "mps" else "not measured on CPU (see process_peak_rss_bytes)"}

    def describe(self) -> dict:
        disk = [weights_on_disk(d) for d in self.dirs]
        return {"device": str(self.device), "precision": str(next(self.models[0].parameters()).dtype).replace("torch.", ""),
                "framework": "PyTorch", "components": [shown(d) for d in self.dirs], "max_len": self.max_len,
                "disk": {"weights_bytes": sum(x["bytes"] for x in disk), "parts": disk}}


class LoraRunner(Runner):
    kind = "lora"
    score_bs = 16  # = lora_qwen --score-batch-size (default)

    def load(self) -> None:
        from mlx_lm import load
        from consulttrace.models import lora_qwen
        self.repo = generators()["qwen2.5-1.5b"]["repo"]
        self.members = []
        for ad in self.spec["adapters"]:
            if ad is not None and not (CKPT / ad / "adapter" / "adapters.safetensors").exists():
                raise SystemExit(f"{self.name}: no adapter in {shown(CKPT / ad / 'adapter')}")
            model, tok = load(self.repo) if ad is None else load(self.repo, adapter_path=str(CKPT / ad / "adapter"))
            model.eval()
            self.members.append((model, tok))
        # the scoring path of the final runs: lora_qwen --score-dtype float32 (default) upcasts every floating-point
        # parameter before scoring (batch-invariant scores; part of load_seconds); --lora-score-dtype bfloat16 = v1 path
        self.score_dtype = getattr(self.args, "lora_score_dtype", None) or "float32"
        if hasattr(lora_qwen, "set_score_dtype"):
            import mlx.core as mx
            self.param_dtypes = [lora_qwen.set_score_dtype(m, self.score_dtype) for m, _ in self.members][0]
            mx.eval([m.parameters() for m, _ in self.members])  # materialise the cast inside the load time
        elif self.score_dtype == "bfloat16":
            self.param_dtypes = None  # an older lora_qwen.py: the model as loaded is the v1 (bf16) path
        else:
            raise SystemExit(f"{self.name}: lora_qwen.py has no set_score_dtype (the float32 scoring path)")
        self.precision = f"{self.score_dtype} scoring, batch {self.score_bs}"
        self.score = lora_qwen.score
        self.active_after_load = mlx_memory()["active"]

    def run_note(self, rows: list[dict]) -> None:
        import numpy as np
        np.mean([self.score(m, t, rows, bs=self.score_bs) for m, t in self.members], axis=0)

    def memory(self) -> dict:
        m = mlx_memory()
        return {"peak_bytes": m["peak"], "peak_source": "mlx get_peak_memory (load + inference)",
                "active_after_load_bytes": self.active_after_load}

    def describe(self) -> dict:
        snap = hf_snapshot(self.repo)
        base = weights_on_disk(snap) if snap else {"path": None, "bytes": None, "files": {}}
        ads = [weights_on_disk(CKPT / a / "adapter", only=("adapters.safetensors",)) for a in self.spec["adapters"] if a]
        total = (base["bytes"] or 0) + sum(x["bytes"] for x in ads) if base["bytes"] is not None else None
        return {"device": "mps (MLX)", "precision": self.precision, "framework": "MLX", "param_dtypes": self.param_dtypes,
                "components": [self.repo] + [shown(CKPT / a / "adapter") for a in self.spec["adapters"] if a],
                "base_revision": pinned_revisions().get(self.repo),
                "disk": {"weights_bytes": total, "parts": [base] + ads,
                         "note": "one base model on disk; the ensemble loads it once per member"
                         if len(self.spec["adapters"]) > 1 else None}}


class LLMRunner(Runner):
    kind = "llm"

    def load(self) -> None:
        from consulttrace.baselines import llm_prompt as lp
        from consulttrace.gen.llm import LocalLLM
        self.lp = lp
        cfg = generators()[self.spec["model"]]
        self.repo = cfg["repo"]
        self.system = lp.SYSTEM
        if self.spec["mode"] == "realdev_shot":
            if not getattr(self.args, "shot_labels", None):
                raise SystemExit(f"{self.name} needs --shot-labels (the reference labels of the example notes)")
            labels = [json.loads(l) for l in open(self.args.shot_labels, encoding="utf-8")]
            data_rows = [json.loads(l) for l in open(self.args.data, encoding="utf-8")]
            data_rows = [r for r in data_rows if r["note_id"] in lp.REALDEV_SHOT_NOTES]
            shots, _ = lp.build_realdev_shots(labels, list(lp.REALDEV_SHOT_NOTES), data_rows)
            self.system = lp.with_examples(lp.SYSTEM, shots)
        self.max_tok = 1500 if "gpt-oss" in self.repo else 200
        self.llm = LocalLLM(self.repo, reasoning_effort=cfg.get("reasoning_effort", "low"))

    def _user(self, rows: list[dict]) -> str:
        return self.lp.user_message(rows)

    def prepare(self, notes) -> None:
        # the system prompt every note shares is prefilled once and reused (gen/llm.py prefix cache), as in the runs
        prompts = [self.llm.encode(self.system, self._user(rows)) for _, rows in notes]
        if hasattr(self.llm, "_get_prefix_cache") and len(prompts) > 1:
            self.llm._get_prefix_cache(prompts)

    def run_note(self, rows: list[dict]) -> dict:
        _, st = self.llm.generate([(self.system, self._user(rows))], max_tokens=self.max_tok, temp=0.0, top_p=1.0,
                                  seed=0, batch_size=1)
        return {"n_prompt_tokens": st["n_prompt_tokens"][0], "n_cached_prefix_tokens": st["n_cached_prefix"],
                "n_output_tokens": st["n_output_tokens"][0]}

    def memory(self) -> dict:
        m = mlx_memory()
        return {"peak_bytes": m["peak"], "peak_source": "mlx get_peak_memory (load + inference)"}

    def describe(self) -> dict:
        snap = hf_snapshot(self.repo)
        disk = weights_on_disk(snap) if snap else {"path": None, "bytes": None, "files": {}}
        return {"device": "mps (MLX)", "precision": "as stored (4-bit / MXFP4 quantised weights)" if "bf16" not in self.repo
                else "bfloat16", "framework": "MLX", "components": [self.repo],
                "base_revision": pinned_revisions().get(self.repo), "mode": self.spec["mode"], "max_tokens": self.max_tok,
                "disk": {"weights_bytes": disk["bytes"], "parts": [disk]}}


RUNNERS = {"bert": BertRunner, "lora": LoraRunner, "llm": LLMRunner}


def measure(runner: Runner, notes: list[tuple[str, list[dict]]], warmup: int = 1, timer=time.perf_counter) -> dict:
    """Load, one-off setup, `warmup` untimed notes, then every other note timed one at a time."""
    if len(notes) <= warmup:
        raise SystemExit(f"need more than {warmup} note(s): the first {warmup} only warm up")
    load_avg_start = os.getloadavg()
    t = timer()
    runner.load()
    load_s = timer() - t
    t = timer()
    runner.prepare(notes)
    setup_s = timer() - t
    t = timer()
    for _, rows in notes[:warmup]:
        runner.run_note(rows)
    warm_s = timer() - t
    per_note = []
    t_all = timer()
    for nid, rows in notes[warmup:]:
        t = timer()
        extra = runner.run_note(rows) or {}
        per_note.append({"note_id": nid, "n_statements": len(rows), "seconds": timer() - t, **extra})
    wall = timer() - t_all
    n_st = sum(p["n_statements"] for p in per_note)
    secs = [p["seconds"] for p in per_note]
    res = {"system": runner.name, "kind": runner.kind, "description": runner.spec.get("description"),
           "load_seconds": load_s, "setup_seconds": setup_s, "warmup_notes": [nid for nid, _ in notes[:warmup]],
           "warmup_seconds": warm_s,
           "timed": {"n_notes": len(per_note), "n_statements": n_st, "wall_seconds": wall,
                     "seconds_per_note": wall / len(per_note),
                     "statements_per_second": n_st / wall if wall > 0 else None,
                     "per_note_seconds": {"min": min(secs), "median": statistics.median(secs), "max": max(secs)}},
           "per_note": per_note, "memory": runner.memory(), **runner.describe(),
           "load_average": {"start": list(load_avg_start), "end": list(os.getloadavg())}}
    if any("n_output_tokens" in p for p in per_note):
        n_out = sum(p.get("n_output_tokens", 0) for p in per_note)
        res["tokens"] = {"prompt_tokens_mean": statistics.mean(p.get("n_prompt_tokens", 0) for p in per_note),
                         "cached_prefix_tokens": per_note[-1].get("n_cached_prefix_tokens"),
                         "output_tokens_mean": n_out / len(per_note),
                         "output_tokens_per_second": n_out / wall if wall > 0 else None}
    return res


def run_one(name: str, args, isolated: bool) -> dict:
    """Measure one system in this process."""
    if name not in SYSTEMS:
        raise SystemExit(f"unknown system {name!r}; known: {sorted(SYSTEMS)}")
    spec = SYSTEMS[name]
    notes = load_notes(args.notes, Path(args.data), args.max_notes)
    if spec["kind"] in ("lora", "llm"):
        mlx_reset_peak()
    runner = RUNNERS[spec["kind"]](name, spec, args)
    res = measure(runner, notes, warmup=args.warmup)
    # ru_maxrss is in bytes on macOS (kilobytes on Linux); meaningful only when the system ran alone in its process
    rss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss * (1 if sys.platform == "darwin" else 1024)
    res["memory"]["process_peak_rss_bytes"] = rss if isolated else None
    del runner
    gc.collect()
    if not isolated:  # --in-process: hand the memory back before the next system
        if spec["kind"] in ("lora", "llm"):
            import mlx.core as mx
            (getattr(mx, "clear_cache", None) or mx.metal.clear_cache)()
        elif spec["kind"] == "bert":
            import torch
            if torch.backends.mps.is_available():
                torch.mps.empty_cache()
    return res


def hardware() -> dict:
    def sysctl(key: str) -> str | None:
        try:
            return subprocess.run(["sysctl", "-n", key], capture_output=True, text=True, timeout=10).stdout.strip() or None
        except Exception:
            return None
    mem = sysctl("hw.memsize")
    gpu_cores = None
    try:
        out = subprocess.run(["system_profiler", "SPDisplaysDataType", "-json"], capture_output=True, text=True, timeout=60)
        gpu_cores = json.loads(out.stdout)["SPDisplaysDataType"][0].get("sppci_cores")
        gpu_cores = int(gpu_cores) if str(gpu_cores).isdigit() else gpu_cores
    except Exception:
        pass
    cpu = sysctl("machdep.cpu.brand_string")
    mem_b = int(mem) if mem and mem.isdigit() else None
    os_s = f"macOS {platform.mac_ver()[0]}" if platform.mac_ver()[0] else platform.platform()
    s = ", ".join(x for x in [cpu, f"{gpu_cores}-core GPU" if gpu_cores else None,
                              f"{mem_b / GIB:.0f} GiB unified memory" if mem_b else None, os_s] if x)
    return {"string": s, "cpu": cpu, "gpu_cores": gpu_cores, "memory_bytes": mem_b, "os": os_s, "machine": platform.machine()}


def software() -> dict:
    out = {"python": platform.python_version()}
    for p in ("mlx", "mlx-lm", "torch", "transformers", "huggingface-hub", "numpy"):
        try:
            out[p] = md.version(p)
        except md.PackageNotFoundError:
            out[p] = None
    return out


def _gib(b) -> str:
    return f"{b / GIB:.2f}" if isinstance(b, (int, float)) else "—"


def _num(x, fmt: str) -> str:
    return format(x, fmt) if isinstance(x, (int, float)) else "—"


def render_md(report: dict) -> str:
    n = report["notes"]
    lines = [f"# Latency and cost of the final systems ({n['split']} notes)", "",
             f"*Generated by `python -m consulttrace.eval.latency` at {report['created_at']}; numbers: `latency.json`.*", "",
             f"**Hardware:** {report['hardware']['string']}. **Cost:** {report['cost']} — every model runs locally, no API "
             f"call is made; energy was not measured.", "",
             f"**Protocol:** {n['n_notes']} {n['split']} notes ({n['n_statements']:,} statements); "
             f"{n['warmup']} warm-up note{'s' if n['warmup'] != 1 else ''} untimed, every other note processed on its own "
             f"and timed (wall clock; model load and one-off setup excluded and reported separately). Each system runs in "
             f"its own process on a shared GPU (load averages in `latency.json`).", "",
             "| System | What | Device, precision | Load (s) | Setup (s) | Seconds / note | Statements / s | Peak memory (GiB) | Weights on disk (GiB) |",
             "|---|---|---|---|---|---|---|---|---|"]
    for s in report["systems"]:
        if s.get("error"):
            lines.append(f"| {s['system']} | {SYSTEMS.get(s['system'], {}).get('description', '?')} | failed: "
                         f"{s['error'][:120]} | — | — | — | — | — | — |")
            continue
        t = s["timed"]
        lines.append(f"| {s['system']} | {s.get('description') or s['kind']} | {s.get('device', '?')}, {s.get('precision', '?')} "
                     f"| {_num(s['load_seconds'], '.1f')} | {_num(s['setup_seconds'], '.1f')} "
                     f"| {_num(t['seconds_per_note'], '.3f')} | {_num(t['statements_per_second'], '.1f')} "
                     f"| {_gib(s['memory'].get('peak_bytes'))} | {_gib(s.get('disk', {}).get('weights_bytes'))} |")
    lines += ["", "Seconds / note and statements / s cover the timed notes only. Setup = the LLMs' one-off prefill of the "
              "system prompt shared by every note. Peak memory: MLX peak (load + inference) for MLX systems; for PyTorch "
              "MPS the largest driver allocation sampled after loading and after every note. Load times depend on the "
              "operating system's file cache (a second load of the same weights is faster). Seed ensembles keep their "
              "three members loaded.", ""]
    return "\n".join(lines)


def write_outputs(report: dict, out_dir: Path) -> tuple[Path, Path]:
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    pj, pm = out_dir / "latency.json", out_dir / "latency.md"
    pj.write_text(json.dumps(report, indent=1) + "\n")
    pm.write_text(render_md(report))
    return pj, pm


def build_report(results: list[dict], notes: list[tuple[str, list[dict]]], args) -> dict:
    return {"what": "ConsultTrace latency and cost benchmark of the final systems (python -m consulttrace.eval.latency)",
            "created_at": datetime.now().astimezone().isoformat(timespec="seconds"),
            "cost": COST, "runs_locally": True, "hardware": hardware(), "software": software(),
            "notes": {"split": args.notes, "data": shown(args.data), "n_notes": len(notes),
                      "n_statements": sum(len(r) for _, r in notes), "warmup": args.warmup,
                      "note_ids": [nid for nid, _ in notes]},
            "protocol": (__doc__ or "").split("\n\n")[1].replace("\n", " ") if __doc__ else None,
            "systems": results}


def _worker_cmd(name: str, a) -> list[str]:
    cmd = [sys.executable, "-m", "consulttrace.eval.latency", "--worker", name, "--notes", a.notes,
           "--data", str(Path(a.data).resolve()), "--max-notes", str(a.max_notes), "--warmup", str(a.warmup),
           "--lora-score-dtype", a.lora_score_dtype]
    return cmd + (["--shot-labels", str(Path(a.shot_labels).resolve())] if a.shot_labels else [])  # the worker runs in ROOT


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--systems", nargs="+", default=[], help=f"any of: {', '.join(SYSTEMS)}")
    ap.add_argument("--notes", default="real_dev", help="split of the notes (real_dev or a synthetic split; never real_test)")
    ap.add_argument("--data", default=str(DATA), help="statement file of those notes (default %(default)s)")
    ap.add_argument("--max-notes", type=int, default=0, help="first N notes by id (smoke tests); 0 = all")
    ap.add_argument("--warmup", type=int, default=1, help="untimed warm-up notes (default %(default)s)")
    ap.add_argument("--shot-labels", default=None, help="reference labels of the real-dev-shot examples (llm_llama70b_realdevshot)")
    ap.add_argument("--lora-score-dtype", choices=("float32", "bfloat16"), default="float32",
                    help="Qwen scoring precision (default float32 = the final runs; bfloat16 = the v1 runs)")
    ap.add_argument("--out-dir", default=str(OUT), help="where latency.json and latency.md go (default results/final)")
    ap.add_argument("--in-process", action="store_true", help="measure every system in this process (debugging)")
    ap.add_argument("--worker", default=None, help=argparse.SUPPRESS)
    a = ap.parse_args(argv)
    if a.worker:  # one system, in its own process; the result goes to the parent on one marked line
        print(MARK + json.dumps(run_one(a.worker, a, isolated=True)), flush=True)
        return
    if not a.systems:
        ap.error("--systems is required")
    unknown = [s for s in a.systems if s not in SYSTEMS]
    if unknown:
        ap.error(f"unknown systems {unknown}; known: {sorted(SYSTEMS)}")
    notes = load_notes(a.notes, Path(a.data), a.max_notes)
    results = []
    for name in a.systems:
        print(f"[{time.strftime('%H:%M:%S')}] {name} ...", flush=True)
        if a.in_process:
            try:
                res = run_one(name, a, isolated=False)
            except (Exception, SystemExit) as e:
                res = {"system": name, "error": f"{type(e).__name__}: {e}"}
        else:
            env = {**os.environ, "HF_HUB_OFFLINE": os.environ.get("HF_HUB_OFFLINE", "1"), "TOKENIZERS_PARALLELISM": "false",
                   "PYTHONPATH": os.pathsep.join([str(ROOT / "src")] + [x for x in [os.environ.get("PYTHONPATH")] if x])}
            p = subprocess.run(_worker_cmd(name, a), capture_output=True, text=True, env=env, cwd=ROOT)
            line = next((l for l in reversed(p.stdout.splitlines()) if l.startswith(MARK)), None)
            res = json.loads(line[len(MARK):]) if p.returncode == 0 and line else \
                {"system": name, "error": f"exit {p.returncode}: " + " | ".join((p.stderr or p.stdout).strip().splitlines()[-3:])}
        if res.get("error"):
            print(f"  FAILED: {res['error']}", flush=True)
        else:
            t = res["timed"]
            print(f"  load {res['load_seconds']:.1f}s, setup {res['setup_seconds']:.1f}s, {t['seconds_per_note']:.3f} s/note, "
                  f"{t['statements_per_second']:.1f} statements/s, peak {_gib(res['memory'].get('peak_bytes'))} GiB, "
                  f"weights {_gib(res.get('disk', {}).get('weights_bytes'))} GiB", flush=True)
        results.append(res)
    pj, pm = write_outputs(build_report(results, notes, a), Path(a.out_dir))
    print(f"wrote {shown(pj)} and {shown(pm)}")
    if any(r.get("error") for r in results):
        raise SystemExit(1)


if __name__ == "__main__":
    main()
