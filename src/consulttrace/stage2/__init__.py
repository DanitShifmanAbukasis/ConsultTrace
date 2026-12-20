"""Stage 2 (exploratory): does a discharge letter preserve or omit each critical recommendation of a consult note?

Synthetic letters pilot only (`data/synthetic/v1/letters/`, written by `consulttrace.gen.letters`); labels by
construction. Modules: `data` (dataset and recommendation units), `matcher` (detector a: lexical / embedding),
`llm_judge` (detector b: local MLX LLM), `metrics` (scoring and note-level bootstrap), `report` (summary and figure),
`run` (CLI).
"""
