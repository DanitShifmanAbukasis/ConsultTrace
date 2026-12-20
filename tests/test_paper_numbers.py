"""The paper's number macros (consulttrace.report.paper_numbers): --check detects a missing or stale paper/numbers.tex, the
dev-dry-run fallback is marked as a draft and never touches the sealed real_test panel files, and every macro is a valid
LaTeX definition whatever characters the sources contain. Every input is an in-memory fixture: the generator's file helpers
are replaced by a dictionary, so no repository file is read (except the paper's own source in the last test) and nothing is
written."""
from __future__ import annotations

import fnmatch
import json
import re
from pathlib import Path

import pytest

from consulttrace.report import paper_numbers as PN

ROOT = Path("/fake-repo")
PAPER = Path(__file__).resolve().parents[1] / "paper" / "ConsultTrace_paper.tex"
NEWCOMMAND = re.compile(r"\\newcommand\{\\([^}]*)\}\{")


def analysis(mode: str = "dev_dry_run", created: str = "2026-12-18T10:00:00+02:00") -> bytes:
    split = "real_test" if mode == "final" else "real_dev"
    return json.dumps({"mode": mode, "evaluation_split": split, "created": created,
                       "settings": {"primary_level": 1 - 0.05 / 3}, "systems": {}, "primary": []}).encode()


def panel_stats(kappa: float) -> bytes:
    return json.dumps({"n_notes": 60, "n_statements": 300, "round0": {"fleiss_kappa_6way": kappa,
                                                                      "fleiss_kappa_binary": kappa}}).encode()


class FakeRepo:
    """A dictionary of repository-relative paths -> bytes standing in for the file system; records every path asked for."""

    def __init__(self, files: dict[str, bytes]):
        self.files = dict(files)
        self.asked: list[str] = []

    def _rel(self, path) -> str:
        rel = Path(path).relative_to(ROOT).as_posix()
        self.asked.append(rel)
        return rel

    def read_bytes(self, path):
        return self.files.get(self._rel(path))

    def exists(self, path):
        return self._rel(path) in self.files

    def glob(self, root, pattern):
        return sorted(p for p in self.files if fnmatch.fnmatch(p, pattern))

    def write_text(self, path, text):
        self.files[self._rel(path)] = text.encode("utf-8")


@pytest.fixture
def repo(monkeypatch):
    fake = FakeRepo({PN.ANALYSIS_DRY: analysis(), "results/final/latency.json": json.dumps({"cost": "free"}).encode()})
    monkeypatch.setattr(PN, "_read_bytes", fake.read_bytes)
    monkeypatch.setattr(PN, "_exists", fake.exists)
    monkeypatch.setattr(PN, "_glob", fake.glob)
    monkeypatch.setattr(PN, "write_text", fake.write_text)
    return fake


def run(*args: str) -> int:
    return PN.main(["--root", str(ROOT), *args])


def numbers(repo: FakeRepo) -> str:
    return repo.files[PN.OUT].decode("utf-8")


def macro(text: str, name: str) -> str:
    m = re.search(r"\\newcommand\{\\" + name + r"\}\{(.*)\}$", text, re.M)
    assert m, name
    return m.group(1)


def test_check_detects_missing_and_stale_numbers_and_never_writes(repo):
    assert run("--check") == 1 and PN.OUT not in repo.files            # missing
    assert run() == 0 and run("--check") == 0                           # written, then up to date
    written = numbers(repo)
    repo.files["results/final/latency.json"] = json.dumps({"cost": "cheap"}).encode()
    assert run("--check") == 1 and numbers(repo) == written            # a changed source makes it stale; --check does not write
    assert run() == 0 and run("--check") == 0
    repo.files[PN.ANALYSIS_FINAL] = analysis("final")
    assert run("--check") == 1                                           # the registered analysis appeared


def test_dry_run_fallback_is_a_draft_and_the_test_panel_is_read_only_in_final_mode(repo):
    repo.files[PN.PANEL_TEST] = panel_stats(0.777)
    assert run() == 0
    text = numbers(repo)
    assert r"\draftnumberstrue" in text and r"\paneltestfalse" in text
    assert PN.ANALYSIS_DRY in text.splitlines()[2]
    assert macro(text, "PanelKappaTest") == "---"
    assert not [p for p in repo.asked if p.startswith("data/real/panel/test/")]

    repo.files[PN.ANALYSIS_FINAL] = analysis("final")
    assert run() == 0
    text = numbers(repo)
    assert r"\draftnumbersfalse" in text and r"\paneltesttrue" in text
    assert PN.ANALYSIS_FINAL in text.splitlines()[2]
    assert macro(text, "PanelKappaTest") == "0.777"
    assert {p for p in repo.asked if p.startswith("data/real/panel/test/")} == {PN.PANEL_TEST}


def test_registration_timeline_comes_from_the_logs(repo):
    repo.files["logs/preregistration.log"] = (
        "2026-12-18 09:14:48 IST SYSTEMS FREEZE: results/final_freeze_manifest.json (created 09:14:38)\n"
        "sha256 737c7ded\n"
        "2026-12-18 09:20:00 IST an unrelated note\n"
        "2026-12-18 10:52:36 IST real_test AI-panel labels frozen (3,336 statements)\n").encode()
    repo.files["logs/test_label_reads.jsonl"] = json.dumps({"time_ist": "2026-12-18T10:53:01+02:00",
                                                            "tool": "final_analysis"}).encode() + b"\n"
    assert run() == 0
    text = numbers(repo)
    rows = re.search(r"\\newcommand\{\\TimelineRows\}\{%\n(.*?)\}$", text, re.S | re.M).group(1).splitlines()
    assert [r.split(" & ")[0] for r in rows] == ["2026-12-18 09:14:48", "2026-12-18 10:52:36", "2026-12-18 10:53:01"]
    assert "single authorised read" in rows[-1] and "unrelated" not in text
    assert macro(text, "RegTimeSystemsFreeze") == "2026-12-18 09:14:48"
    assert macro(text, "RegTimeTestRead") == "2026-12-18 10:53:01" and macro(text, "TestLabelReads") == "1"
    assert macro(text, "RegTimePthreeChoice") == "---"                  # an entry missing from the log


def test_macros_are_valid_latex_for_special_characters(repo):
    assert PN.tex("a_b & 5% #1 $x {y} ~^\\") == (r"a\_b \& 5\% \#1 \$x \{y\} \textasciitilde{}\textasciicircum{}"
                                                  r"\textbackslash{}")
    assert PN.tex("κ ≥ 0.9 — Δ") == r"$\kappa$ $\geq$ 0.9 --- $\Delta$"
    assert PN.texnum("-0.081 [-0.231, +0.065]") == r"\textminus{}0.081 [\textminus{}0.231, +0.065]"
    assert PN.texnum("3.1%") == r"3.1\%" and PN.texnum("5.02e-06") == r"$5.02\times 10^{-6}$"
    assert PN.mname("P1", "delta F2") == "PoneDeltaFtwo"

    repo.files["results/final/latency.json"] = json.dumps({"cost": "50% off_peak & #1 {local} $0 ~"}).encode()
    assert run() == 0
    text = numbers(repo)
    assert macro(text, "LatencyCost") == r"50\% off\_peak \& \#1 \{local\} \$0 \textasciitilde{}"
    names = NEWCOMMAND.findall(text)
    assert names and all(re.fullmatch(r"[A-Za-z]+", n) for n in names) and len(names) == len(set(names))
    lines = [re.sub(r"\{%$", "{", l) for l in text.splitlines() if not l.startswith("%")]   # "{%" ends a line on purpose
    body = re.sub(r"\\[{}%$&#_]", "", re.sub(r"\\\\", " ", "\n".join(lines)))   # drop row ends, then escapes
    assert body.count("{") == body.count("}")
    assert "%" not in body                                               # no unescaped comment character in a definition


def test_the_paper_uses_only_macros_that_are_always_defined():
    defined = set(NEWCOMMAND.findall(PN.build(PN.Inputs(fa=None))))     # every input missing
    assert defined == set(NEWCOMMAND.findall(PN.build(PN.Inputs(fa=json.loads(analysis("final"))))))
    source = "\n".join(re.sub(r"(?<!\\)%.*", "", l) for l in PAPER.read_text().splitlines())
    own = set(re.findall(r"\\(?:re)?newcommand\*?\{?\\([A-Za-z]+)", source))
    used = set(re.findall(r"\\([A-Za-z]+)", source))
    generated_style = {u for u in used if re.match(r"[A-Z][a-z]+[A-Z]", u) and u not in own}
    latex_names = {"IfFileExists", "GenericWarning", "LaTeX", "TeX", "FloatBarrier"}   # FloatBarrier: package placeins
    assert not sorted(generated_style - defined - latex_names)


def systems_table(rows) -> bytes:
    """A tables/systems.csv with the columns the threshold-transfer macros read."""
    head = "system,split,operating_point,f2\n"
    return (head + "".join(f"{s},real_test,{op},{f2}\n" for s, op, f2 in rows)).encode()


def test_threshold_transfer_counts_each_prediction_file_set_once(repo):
    fa = json.loads(analysis("final"))
    fa["systems"] = {n: {"available": True, "kind": "ensemble", "prediction_dirs": [d]}
                     for n, d in (("lora", "lora_s13"), ("lora_best", "lora_s13"), ("bert", "bert_s13"),
                                  ("lora_twin", "twin"))}
    repo.files[PN.ANALYSIS_FINAL] = json.dumps(fa).encode()
    repo.files["results/final/tables/systems.csv"] = systems_table([
        ("lora", "real_dev_threshold", 0.576), ("lora", "synthetic_dev_threshold", 0.463),
        ("lora_best", "real_dev_threshold", 0.576), ("lora_best", "synthetic_dev_threshold", 0.463),   # = lora
        ("bert", "real_dev_threshold", 0.520), ("bert", "synthetic_dev_threshold", 0.483),
        ("lora_twin", "real_dev_threshold", 0.487), ("lora_twin", "synthetic_dev_threshold", 0.493),
        ("llama", "answers", 0.569)])                                                                # no threshold
    assert run() == 0
    text = numbers(repo)
    assert macro(text, "CalibSystemsN") == "3"
    assert macro(text, "CalibGainMedian") == "+0.04"                   # median of +0.113, +0.037, -0.006
    assert macro(text, "CalibGainMin") == r"\textminus{}0.006" and macro(text, "CalibGainMax") == "+0.113"
    assert macro(text, "CalibGainPositive") == "2"


def test_deliberation_accuracy_and_floors_on_the_same_silver_labels(repo):
    repo.files["data/synthetic/panel_validation/final/stats.json"] = json.dumps({"reference": {
        "final_on_deliberated": {"n": 15, "accuracy_6way": 0.4, "accuracy_binary": 1.0},
        "r0_majority_on_deliberated": {"n": 15, "accuracy_6way": 7 / 15, "accuracy_binary": 1.0}}}).encode()
    repo.files["results/metrics/summary.csv"] = (b"model,split,f2,recall,precision,fp_per_note\n"
                                                 b"rules_section,real_test,0.5165,0.8174,0.2089,5.933\n"
                                                 b"tfidf_lr@realdev,real_test,0.4828,0.6087,0.2642,3.25\n")
    assert run() == 0                                                    # dry run: no floor comparison
    assert macro(numbers(repo), "PanelDelibFinalSixSyn") == r"40.0\%"
    assert macro(numbers(repo), "PanelDelibRzeroSixSyn") == r"46.7\%"
    assert macro(numbers(repo), "FloorMarginMin") == "---" and macro(numbers(repo), "SilverLoraFtwo") == "---"
    fa = json.loads(analysis("final"))
    fa["sensitivity"] = {"label_sets": {"silver": {"thresholds_fixed": [
        {"id": "P1", "available": True, "a": "lora", "b": "lora_twin",
         "result": {"n_critical": 115, "a": {"f2": 0.5894}, "b": {"f2": 0.5081}}},
        {"id": "P2", "available": True, "a": "bert", "b": "llama",
         "result": {"n_critical": 115, "a": {"f2": 0.4953}, "b": {"f2": 0.6108}}}]}}}
    repo.files[PN.ANALYSIS_FINAL] = json.dumps(fa).encode()
    assert run() == 0
    text = numbers(repo)
    assert (macro(text, "SilverLoraFtwo"), macro(text, "SilverLlamaFtwo"), macro(text, "SilverNCritical")) == \
        ("0.589", "0.611", "115")
    assert macro(text, "MidtermRuleFtwo") == "0.516" and macro(text, "MidtermTfidfFtwo") == "0.483"
    assert (macro(text, "FloorMarginMin"), macro(text, "FloorMarginMax")) == ("0.07", "0.10")   # BERT, twin: below


def test_abstract_length_expands_the_generated_numbers():
    paper = (r"\begin{abstract}" "\n" r"\noindent The highest F2 (\BestFtwo) had 72\% of the---cases. % a comment"
             "\n" r"\end{abstract}")
    numbers_tex = "\\newcommand{\\BestFtwo}{0.645}\n"
    assert PN.abstract_text(paper, numbers_tex) == "The highest F2 (0.645) had 72% of the—cases."
    assert len(PN.abstract_text(PAPER.read_text(), PN.build(PN.Inputs(fa=None)))) <= PN.ARXIV_ABSTRACT_LIMIT


def test_open_weight_disagreements_and_matched_flags_come_from_the_json(repo):
    labels = ["CRITICAL", "HISTORY", "RULED_OUT", "DONE_INPATIENT", "INPATIENT_PLAN", "OTHER"]
    matrix = [[26, 4, 0, 2, 7, 0], [0, 232, 0, 0, 1, 3], [0, 3, 2, 1, 1, 5],      # rows: Claude panel; columns: open weight
              [0, 21, 0, 13, 6, 13], [11, 0, 0, 0, 64, 4], [0, 250, 2, 10, 8, 567]]
    repo.files["results/final/panel_open_weight_check.json"] = json.dumps({"vs_claude_final": {
        "n": 1256, "confusion": {"labels": labels, "matrix": matrix},
        "critical": {"reference_critical": 39, "panel_critical": 37, "tp": 26},
        "bootstrap_95": {"kappa_binary": {"lo": 0.4014, "hi": 0.8204}}}}).encode()
    side = {"tp": 1, "fp": 2, "fp_by_type": {}, "found_by_subtype": {"MED_START": "1 of 19"}}
    repo.files["results/final/posthoc_dev_checks.json"] = json.dumps({"pairs": [{
        "a": "lora", "b": "lora_twin", "flags_at_real_dev_threshold": {"lora": 91, "lora_twin": 138},
        "matched": [{"k": 138, "a": side, "b": {**side, "tp": 26}},                     # not in the order of the flags
                    {"k": 91, "a": {**side, "fp_by_type": {"INPATIENT_PLAN": 40}}, "b": side}]}]}).encode()
    assert run() == 0
    text = numbers(repo)
    assert (macro(text, "OwBinDisagree"), macro(text, "OwBinDisagreeCritPlan"), macro(text, "OwOtherToHistory")) == \
        ("24", "18", "250")                                                  # 13 + 11 disagreements; 7 + 11 on the plan boundary
    assert macro(text, "OwKappaBinCI") == "[0.401, 0.820]" and macro(text, "OwFleissBin") == "---"
    assert (macro(text, "PhPoneKa"), macro(text, "PhPoneKb")) == ("91", "138")
    assert macro(text, "PhPoneKaAFPInpatientPlan") == "40" and macro(text, "PhPoneKbBFound") == "26"
    assert macro(text, "PhPthreeKa") == "---"                                 # pair missing: defined, not invented
