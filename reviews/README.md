# Data-quality checks (LLM-based)

This folder holds the two quality checks of the training data that the project reports:

| Check | Scope | Output |
|---|---|---|
| QA-DATA — blind review of the synthetic labels | a fixed stratified sample of 60 final synthetic notes (1,948 statements; all generators and splits): label errors per statement, missed critical content, realism, segmentation. Two blind reviewers (30 notes each), then adjudication of their disagreements after seeing the key | `testing_agents/qa_synthetic_review.{md,jsonl}`, `qa_synthetic_review_summary.json`, the blind labels and the sample (`qa_synthetic_blind_*.jsonl`, `qa_synthetic_sample.json`); task: `testing_agents/prompts/QA-DATA_synthetic_review.md` |
| QA-KB — clinical audit of the knowledge base | 24 knowledge-base archetypes (3 per specialty): label correctness, clinical correctness, compatibility of any subset of items | `testing_agents/qa_kb_audit.md`; the resulting label corrections: `configs/kb/corrections_v1.jsonl` (decision D18) |

**Main QA-DATA numbers** (`testing_agents/qa_synthetic_review.md`): blind reviewers vs the dataset labels, CRITICAL vs not:
agreement 98.5%, Cohen's κ 0.919; binary label errors 0.56% [0.3%, 1.0%]; 0 of 462 planted items wrong. The midterm talk and README §4.1 read these numbers. The
human read of the same notes planned at the midterm (`annotation_tool/`) was superseded by the AI judge panel (decision
D37; approved by the course instructor, D41), which was validated on 30 synthetic notes with known labels (README §4.4).

**Limitation.** Both checks were run by LLM agents (Claude Opus 5.5) — the same model that wrote the knowledge base and
the silver labels of the real notes — so they are not independent of the data they check (decision D20), and two calls
of one model are not two independent annotators. No independent human verification was made: the planned human read
(`annotation_tool/`) was superseded by the AI judge panel (D37), whose judges are LLMs too (README §4.4).

The error analysis of the real dev notes was written by a separate dev-only agent
(`results/error_analysis/prompts/error_analysis_agent.md`); it is an analysis step, not a quality check.
