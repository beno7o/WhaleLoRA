# AI usage

| Tool | What it was used for |
| --- | --- |
| Claude (Anthropic), in Claude Code | choosing the project direction from my earlier work; drafting the specification; writing most of the code in `src/`, `app/`, `tests/` and `scripts/` from my design decisions; running the training and evaluation; drafting the Markdown documentation |

How I used it and what I checked myself:

- The design comes from my önlab project (cleaning, the grouped and session splits, selecting on
  validation macro-F1 instead of loss, bootstrap intervals over recordings). The assistant applied
  these decisions to the AST + LoRA setting.
- I reviewed the code, the training logs and every number in `EVALUATION.md` against the files in
  `results/`.
- The data cleaning code and the reference models (EfficientNet-B0, Perch 2.0) are from my önlab
  project, written earlier and linked in `DATA.md`; they are not presented as part of this homework.
- No AI-generated data is used anywhere: all training and test data are real Watkins recordings.
