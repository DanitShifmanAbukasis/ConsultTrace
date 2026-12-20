"""ConsultTrace AI judge panel: five LLM judges with distinct clinical roles label every statement blind, deliberate on
the statements they disagree on (up to three rounds), and the panel's decision becomes the reference label
(protocol: docs/panel_protocol.md).

The judges themselves are LLM sub-agents run by the orchestrator; this package builds everything around them. Every
module is a command-line tool (PYTHONPATH=src .venv/bin/python -m consulttrace.panel.<module> --help):

  prompts      prompts/panel/judge_<role>.md generated from core.md + roles.md + the guidelines (verbatim); SHA256SUMS
  sample_syn   the 30-note synthetic validation sample (data/synthetic/panel_validation/sample.json)
  packets      label-free round-0 packets of a phase: syn | dev | test (test only after the systems freeze)
  validate     check a judge's output file and list the statement ids to re-run
  aggregate    consensus after a round: deliberation packets for the next round, or the final labels
  stats        agreement statistics: Fleiss / Cohen kappa, label changes, agreement with dataset or silver labels
  transcripts  readable deliberation transcripts and a ranked list of showcase candidates

Shared definitions (labels, judges, file layout, the decision rule) are in consulttrace.panel.common.
"""
