"""Prompted-LLM parser p2, the real-dev-shot prompt, the re-parse tool and the latency benchmark (no model is loaded)."""
from __future__ import annotations

import hashlib
import json
import random
import re

import pytest

pytest.importorskip("mlx", reason="the prompted-LLM baseline imports MLX (Apple silicon only)")

from consulttrace.baselines import llm_prompt as lp
from consulttrace.baselines import reparse_llm
from consulttrace.eval import latency as L


def _parse_v1(text: str, n: int):
    """The midterm parser, verbatim (reference for 'unchanged otherwise')."""
    m = re.findall(r"\[[\d,\s]*\]", text)
    if not m:
        return None
    try:
        vals = json.loads(m[-1])
    except Exception:
        return None
    return sorted({int(v) for v in vals if 1 <= int(v) <= n})


def _write_jsonl(path, rows):
    path.write_text("".join(json.dumps(r) + "\n" for r in rows))
    return path


def _stmts(note_id: str, split: str, n: int, crit=(), prefix="") -> list[dict]:
    return [{"statement_id": f"{note_id}#{i}", "note_id": note_id, "split": split, "section": "PLAN" if i % 2 else None,
             "text": f"{prefix}{note_id} statement {i}", "prev_text": "", "next_text": "", "binary": int(i in crit)}
            for i in range(n)]


# ---------------------------------------------------------------------------------------------------------------- parser
@pytest.mark.parametrize("text,n,expected", [
    ('```json\n["22", "23"]\n```', 24, [22, 23]),          # the two synthetic replies v1 could not read
    ('["24","26","27"]', 28, [24, 26, 27]),
    ('[\n  "3",\n  5\n]', 10, [3, 5]),                     # quoted and bare integers mixed
    ('["30", "2"]', 24, [2]),                               # out-of-range numbers dropped as for bare lists
])
def test_parse_answer_reads_quoted_integers(text, n, expected):
    assert _parse_v1(text, n) is None
    assert lp.parse_answer(text, n) == expected


@pytest.mark.parametrize("text", [
    "['22', '23']", '["22a"]', '[" 22"]', '["2.5"]', '["22",]', '[1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12,', "none", "",
])
def test_parse_answer_still_rejects_everything_else(text):
    assert lp.parse_answer(text, 30) is None


def test_parse_answer_unchanged_wherever_v1_finds_a_list():
    cases = ["[12, 15]", "[]", "[ ]", "Answer: [3]. Draft: [4, 5]", '[3] and later ["4"]', "[1,,2]", "[07]", "[0, 1, 99]",
             '```json\n[2, 9]\n```', "[5]\n[]", '["1", "2"]', 'first ["7"] then ["8", 9]']
    rng = random.Random(16)
    alphabet = ['[', ']', '"', ',', ' ', '1', '2', '7', '0', 'a', '\n']
    cases += ["".join(rng.choice(alphabet) for _ in range(rng.randint(1, 14))) for _ in range(5000)]
    n_quoted_only = 0
    for t in cases:
        old, new = _parse_v1(t, 25), lp.parse_answer(t, 25)
        if re.findall(r"\[[\d,\s]*\]", t):
            assert new == old, t  # v1 found a list: identical result (including None for unparseable JSON)
        elif new is not None:
            n_quoted_only += 1
            assert old is None and re.search(r'"\d+"', t), t
    assert n_quoted_only > 0


# ------------------------------------------------------------------------------------------------- real-dev-shot prompt
def test_build_realdev_shots_takes_labels_from_the_label_file():
    data = _stmts("mts-a", "real_dev", 4, crit=(0,)) + _stmts("mts-b", "real_dev", 3)
    labels = _stmts("mts-a", "real_dev", 4, crit=(1, 3)) + _stmts("mts-b", "real_dev", 3, crit=(2,))
    shots, info = lp.build_realdev_shots(labels, ["mts-b", "mts-a"], data)
    assert [q for q, _ in shots] == [lp.render_note(data[4:]), lp.render_note(data[:4])]  # all statements, prompt order
    assert [a for _, a in shots] == ["[3]", "[2, 4]"]  # 1-based numbers of the label file's CRITICAL statements
    assert info == {"mts-b": {"n_statements": 3, "answer": [3]}, "mts-a": {"n_statements": 4, "answer": [2, 4]}}
    text_free = [{k: v for k, v in r.items() if k not in ("text", "section")} for r in labels]
    assert lp.build_realdev_shots(text_free, ["mts-b", "mts-a"], data)[0] == shots  # text taken from --data
    with pytest.raises(SystemExit, match="segmented differently"):
        lp.build_realdev_shots(labels[:3] + labels[4:], ["mts-a"], data)
    with pytest.raises(SystemExit, match="real_dev"):
        lp.build_realdev_shots(_stmts("mts-t", "real_test", 2, crit=(0,)), ["mts-t"])
    with pytest.raises(SystemExit, match="no binary"):
        lp.build_realdev_shots([{**labels[0], "binary": None}], ["mts-a"])
    with pytest.raises(SystemExit, match="differs"):
        lp.build_realdev_shots(labels, ["mts-a"], [{**r, "text": r["text"] + "!"} for r in data])


class FakeLLM:
    calls: list = []
    prefix_calls: list = []

    def __init__(self, repo, reasoning_effort="low"):
        self.repo = repo

    def encode(self, system, user):
        return [system, user]

    def _get_prefix_cache(self, prompts):
        FakeLLM.prefix_calls.append(len(prompts))

    def generate(self, pairs, max_tokens=200, temp=0.0, top_p=1.0, seed=0, batch_size=16):
        FakeLLM.calls.append(list(pairs))
        return ['```json\n["1", "2"]\n```'] * len(pairs), {
            "seconds": 0.0, "n_prompt_tokens": [10] * len(pairs), "n_cached_prefix": 0, "n_output_tokens": [7] * len(pairs)}


def test_realdev_shot_run_excludes_the_examples_and_records_provenance(tmp_path, monkeypatch):
    monkeypatch.setattr(lp, "LocalLLM", FakeLLM)
    FakeLLM.calls, FakeLLM.prefix_calls = [], []
    rows = (_stmts("mts-a", "real_dev", 4, prefix="SHOT-A ") + _stmts("mts-b", "real_dev", 3, prefix="SHOT-B ")
            + _stmts("mts-c", "real_dev", 5) + _stmts("mts-d", "real_dev", 2) + _stmts("mts-t", "real_test", 3))
    data = _write_jsonl(tmp_path / "statements.jsonl", rows)
    labels = _write_jsonl(tmp_path / "labels.jsonl", _stmts("mts-a", "real_dev", 4, (2,), "SHOT-A ")
                          + _stmts("mts-b", "real_dev", 3, (0, 1), "SHOT-B "))
    argv = ["--model", "qwen2.5-1.5b", "--mode", "realdev_shot", "--shot-notes", "mts-a,mts-b", "--shot-labels", str(labels),
            "--data", str(data), "--splits", "real_dev,real_test", "--name", "toy_realdevshot", "--out-root", str(tmp_path)]
    lp.main(argv)
    pairs = [p for call in FakeLLM.calls for p in call]
    assert [len(c) for c in FakeLLM.calls] == [2, 1]  # default batch size 2 for this mode
    assert FakeLLM.prefix_calls == [3]  # the shared prompt is cached once from all prompts of the run
    users = "\n".join(u for _, u in pairs)
    assert "SHOT-" not in users and "mts-c statement 4" in users and "mts-t statement 2" in users
    system = pairs[0][0]
    assert {s for s, _ in pairs} == {system}
    assert system == lp.with_examples(lp.SYSTEM, [(lp.render_note(rows[:4]), "[3]"), (lp.render_note(rows[4:7]), "[1, 2]")])
    out = tmp_path / "toy_realdevshot"
    dev = [json.loads(l) for l in open(out / "real_dev.jsonl")]
    assert sorted({p["note_id"] for p in dev}) == ["mts-c", "mts-d"]  # the examples can never be evaluated
    assert [p["pred"] for p in dev if p["note_id"] == "mts-c"] == [1, 1, 0, 0, 0]  # quoted reply read by parser p2
    assert {json.loads(l)["note_id"] for l in open(out / "real_test.jsonl")} == {"mts-t"}
    cfg = json.loads((out / "config.json").read_text())
    assert cfg["prompt_version"] == "llm_baseline_v1_realdevshot" and cfg["parser_version"] == "p2"
    assert cfg["shot_note_ids"] == ["mts-a", "mts-b"] and cfg["excluded_note_ids"] == {"real_dev": ["mts-a", "mts-b"]}
    assert cfg["shot_labels"]["sha256"] == hashlib.sha256(labels.read_bytes()).hexdigest()
    assert cfg["system_prompt_sha256"] == hashlib.sha256(system.encode()).hexdigest()
    assert cfg["shot_examples"]["mts-b"] == {"n_statements": 3, "answer": [1, 2]}
    assert "SHOT-" not in (out / "config.json").read_text()  # the examples' note text stays out of the config
    assert cfg["sampled_note_ids"] == {"real_dev": ["mts-c", "mts-d"], "real_test": ["mts-t"]} and cfg["parse_failures"] == 0
    raw = [json.loads(l) for l in open(out / "raw_responses.jsonl")]
    assert {r["system_prompt_sha256"] for r in raw} == {cfg["system_prompt_sha256"]} and len(raw) == 3
    lp.main(argv)  # resume: nothing left to run
    assert len(FakeLLM.calls) == 2
    _write_jsonl(labels, _stmts("mts-a", "real_dev", 4, (0,), "SHOT-A ") + _stmts("mts-b", "real_dev", 3, (0, 1), "SHOT-B "))
    lp.main(argv)  # other example labels = another prompt: every note runs again, old replies are not reused
    assert len(FakeLLM.calls) == 4 and FakeLLM.prefix_calls == [3, 3]
    cfg2 = json.loads((out / "config.json").read_text())
    assert cfg2["system_prompt_sha256"] != cfg["system_prompt_sha256"]
    assert cfg2["shot_examples"]["mts-a"]["answer"] == [1]


# ------------------------------------------------------------------------------------------------------------- reparse
def _toy_system(tmp_path, test_response):
    rows = _stmts("syn-1", "test_id", 3) + _stmts("syn-2", "test_id", 2) + _stmts("mts-d", "real_dev", 2) \
        + _stmts("mts-t", "real_test", 2)
    data = _write_jsonl(tmp_path / "statements.jsonl", rows)
    src = tmp_path / "preds" / "llm_toy"
    src.mkdir(parents=True)
    sig = lambda nid: hashlib.sha1("|".join(r["statement_id"] for r in rows if r["note_id"] == nid).encode()).hexdigest()[:12]  # noqa: E731

    def rec(sp, nid, resp, n):
        return {"split": sp, "note_id": nid, "prompt_version": "llm_baseline_v1", "statements_sig": sig(nid),
                "n_statements": n, "response": resp, "parsed": _parse_v1(resp, n) if isinstance(resp, str) else None}
    _write_jsonl(src / "raw_responses.jsonl", [
        rec("test_id", "syn-1", "[1]", 3), rec("test_id", "syn-1", '```json\n["2", "3"]\n```', 3),  # the last reply wins
        rec("test_id", "syn-2", "[2]", 2), rec("real_dev", "mts-d", "[1, 2, 3, 4, 5, 6,", 2),
        rec("real_test", "mts-t", test_response, 2)])
    (src / "config.json").write_text(json.dumps({
        "model": "toy", "repo": "toy/repo", "mode": "zero", "prompt_version": "llm_baseline_v1", "parse_failures": 3,
        "sampled_note_ids": {"real_dev": ["mts-d"], "real_test": ["mts-t"], "test_id": ["syn-1", "syn-2"]},
        "max_notes_per_split": 0}))
    return src, data


def test_reparse_writes_a_new_folder_and_prints_no_test_counts(tmp_path):
    src, data = _toy_system(tmp_path, '["1"]')
    before = {f.name: f.read_bytes() for f in src.iterdir()}
    out, lines = tmp_path / "out" / "llm_toy_p2", []
    counts = reparse_llm.reparse(src, out, [data], log=lines.append)
    assert {f.name: f.read_bytes() for f in src.iterdir()} == before  # the source folder is untouched
    assert counts == {"test_id": {"notes": 2, "parse_failures_stored": 1, "parse_failures_p2": 0, "notes_answer_changed": 1,
                                  "statements_decision_changed": 2},
                      "real_dev": {"notes": 1, "parse_failures_stored": 1, "parse_failures_p2": 1, "notes_answer_changed": 0,
                                   "statements_decision_changed": 0}}
    assert "real_test: written" in lines and not any(l.startswith("real_test") and l != "real_test: written" for l in lines)
    preds = [json.loads(l) for l in open(out / "test_id.jsonl")]
    assert [(p["note_id"], p["pred"], p["parse_failed"]) for p in preds] == [
        ("syn-1", 0, False), ("syn-1", 1, False), ("syn-1", 1, False), ("syn-2", 0, False), ("syn-2", 1, False)]
    assert [json.loads(l)["pred"] for l in open(out / "real_test.jsonl")] == [1, 0]
    cfg = json.loads((out / "config.json").read_text())
    assert cfg["parser_version"] == "p2" and cfg["parse_failures"] == 1 and "real_test" not in cfg["reparse_counts"]
    assert cfg["reparsed_from"]["raw_responses_sha256"] == hashlib.sha256((src / "raw_responses.jsonl").read_bytes()).hexdigest()
    with pytest.raises(SystemExit, match="already holds"):
        reparse_llm.reparse(src, out, [data], log=lines.append)


def test_reparse_of_selected_splits_never_reads_test_replies(tmp_path):
    src, data = _toy_system(tmp_path, None)  # a real_test reply that would crash the parser if it were read
    out = tmp_path / "out" / "llm_toy_p2"
    reparse_llm.main(["--system", "llm_toy", "--splits", "test_id,real_dev", "--data", str(data),
                      "--pred-root", str(src.parent), "--out-root", str(out.parent)])
    assert sorted(f.name for f in out.iterdir()) == ["config.json", "real_dev.jsonl", "test_id.jsonl"]
    raw = [json.loads(l) for l in open(src / "raw_responses.jsonl")]
    _write_jsonl(src / "raw_responses.jsonl", [{**r, "statements_sig": "stale"} if r["note_id"] == "syn-2" else r for r in raw])
    with pytest.raises(SystemExit, match="do not match"):
        reparse_llm.reparse(src, tmp_path / "out2", [data], splits=["test_id"])


# ------------------------------------------------------------------------------------------------------------- latency
class ToyRunner(L.Runner):
    """Advances a fake clock: load 2 s, setup 0.5 s, 0.01 s per statement."""
    kind = "toy"

    def __init__(self, clock):
        super().__init__("toy_system", {"description": "toy model"})
        self.clock = clock

    def load(self):
        self.clock[0] += 2.0

    def prepare(self, notes):
        self.clock[0] += 0.5

    def run_note(self, rows):
        self.clock[0] += 0.01 * len(rows)
        return {"n_prompt_tokens": 100, "n_output_tokens": 4}

    def memory(self):
        return {"peak_bytes": 3 * L.GIB}

    def describe(self):
        return {"device": "cpu", "precision": "float32", "disk": {"weights_bytes": L.GIB}}


def _toy_notes():
    return [(f"mts-{i}", [{"text": "x"}] * n) for i, n in enumerate((10, 20, 30))]


def test_latency_measure_excludes_load_and_warmup(monkeypatch):
    clock = [0.0]
    res = L.measure(ToyRunner(clock), _toy_notes(), warmup=1, timer=lambda: clock[0])
    assert res["load_seconds"] == pytest.approx(2.0) and res["setup_seconds"] == pytest.approx(0.5)
    assert res["warmup_notes"] == ["mts-0"] and res["warmup_seconds"] == pytest.approx(0.1)
    t = res["timed"]
    assert (t["n_notes"], t["n_statements"]) == (2, 50)
    assert t["wall_seconds"] == pytest.approx(0.5) and t["seconds_per_note"] == pytest.approx(0.25)
    assert t["statements_per_second"] == pytest.approx(100.0)
    assert t["per_note_seconds"] == pytest.approx({"min": 0.2, "median": 0.25, "max": 0.3})
    assert [p["note_id"] for p in res["per_note"]] == ["mts-1", "mts-2"]
    assert res["tokens"]["output_tokens_per_second"] == pytest.approx(16.0)
    with pytest.raises(SystemExit):
        L.measure(ToyRunner([0.0]), _toy_notes()[:1], warmup=1)


def test_latency_report_schema(tmp_path, monkeypatch):
    monkeypatch.setattr(L, "hardware", lambda: {"string": "Toy chip, 8 GiB unified memory", "cpu": "Toy chip"})
    clock = [0.0]
    res = L.measure(ToyRunner(clock), _toy_notes(), timer=lambda: clock[0])
    args = type("A", (), {"notes": "real_dev", "data": tmp_path / "x.jsonl", "warmup": 1})()
    report = L.build_report([res, {"system": "llm_llama70b_zero", "error": "exit 1: out of memory"}], _toy_notes(), args)
    pj, pm = L.write_outputs(report, tmp_path / "final")
    back = json.loads(pj.read_text())
    assert back["cost"] == "local hardware, $0 API" and back["runs_locally"] is True
    assert {"hardware", "software", "notes", "protocol", "systems", "created_at"} <= set(back)
    assert back["notes"] == {"split": "real_dev", "data": str(tmp_path / "x.jsonl").replace(str(L.Path.home()), "~", 1),
                             "n_notes": 3, "n_statements": 60, "warmup": 1, "note_ids": ["mts-0", "mts-1", "mts-2"]}
    s = back["systems"][0]
    for key in ("load_seconds", "setup_seconds", "warmup_seconds", "timed", "memory", "disk", "device", "load_average"):
        assert key in s, key
    md = pm.read_text()
    assert "| System | What |" in md and "| toy_system | toy model | cpu, float32 | 2.0 | 0.5 | 0.250 | 100.0 | 3.00 | 1.00 |" in md
    assert "failed: exit 1: out of memory" in md and "$0 API" in md


def test_latency_notes_never_real_test(tmp_path):
    data = _write_jsonl(tmp_path / "s.jsonl", _stmts("mts-b", "real_dev", 2) + _stmts("mts-a", "real_dev", 3)
                        + _stmts("mts-t", "real_test", 2))
    for split in ("real_test", "real_other", ""):
        with pytest.raises(SystemExit, match="firewall"):
            L.load_notes(split, data)
    notes = L.load_notes("real_dev", data)
    assert [nid for nid, _ in notes] == ["mts-a", "mts-b"] and len(notes[0][1]) == 3
    assert "binary" not in notes[0][1][0]  # no labels are carried into the benchmark
    assert [nid for nid, _ in L.load_notes("real_dev", data, max_notes=1)] == ["mts-a"]


def test_latency_llm_runner_caches_the_shared_prompt_and_builds_the_realdev_shot_prompt(tmp_path, monkeypatch):
    from consulttrace.gen import llm as gen_llm
    for attr in ("encode", "generate", "_get_prefix_cache"):  # the parts of LocalLLM the benchmark relies on
        assert callable(getattr(gen_llm.LocalLLM, attr))
    seen = {}

    class Fake:
        def __init__(self, repo, reasoning_effort="low"):
            seen["repo"] = repo

        def encode(self, system, user):
            return [ord(c) for c in system + user]

        def _get_prefix_cache(self, prompts):
            seen["n_prefix_prompts"] = len(prompts)

        def generate(self, pairs, **kw):
            seen.setdefault("systems", set()).update(s for s, _ in pairs)
            return ["[1]"], {"seconds": 0.0, "n_prompt_tokens": [50], "n_cached_prefix": 40, "n_output_tokens": [3]}

    monkeypatch.setattr(gen_llm, "LocalLLM", Fake)
    rows = _stmts("mts-3133", "real_dev", 3, prefix="EX1 ") + _stmts("mts-3859", "real_dev", 2, prefix="EX2 ") \
        + _stmts("mts-x", "real_dev", 2) + _stmts("mts-y", "real_dev", 4)
    data = _write_jsonl(tmp_path / "s.jsonl", rows)
    labels = _write_jsonl(tmp_path / "labels.jsonl", _stmts("mts-3133", "real_dev", 3, (1,), "EX1 ")
                          + _stmts("mts-3859", "real_dev", 2, (), "EX2 "))
    args = type("A", (), {"shot_labels": str(labels), "data": str(data)})()
    runner = L.LLMRunner("llm_llama70b_realdevshot", L.SYSTEMS["llm_llama70b_realdevshot"], args)
    res = L.measure(runner, L.load_notes("real_dev", data), timer=iter(range(100)).__next__)
    assert seen["repo"] == L.generators()["llama-3.3-70b"]["repo"] and seen["n_prefix_prompts"] == 4
    assert seen["systems"] == {lp.with_examples(lp.SYSTEM, [(lp.render_note(rows[:3]), "[2]"), (lp.render_note(rows[3:5]), "[]")])}
    assert res["timed"]["n_notes"] == 3 and res["tokens"]["cached_prefix_tokens"] == 40
    with pytest.raises(SystemExit, match="shot-labels"):
        L.LLMRunner("llm_llama70b_realdevshot", L.SYSTEMS["llm_llama70b_realdevshot"],
                    type("A", (), {"shot_labels": None, "data": str(data)})()).load()
