# AI usage

## Tools

| Tool | Used for |
| --- | --- |
| Claude Code (Anthropic's coding assistant) | proposing the concrete design, drafting the specification, writing the code, starting and monitoring the experiments, the analysis and figures, first drafts of all Markdown documents |

No other AI tool was used for this homework.

## Who did what

| Part | Me | Claude Code |
| --- | --- | --- |
| Direction | chose to build on my önlab project, to stay with deep learning and to keep the system simple; raised that Watkins is too clean (no empty or noisy recordings) | proposed AST + LoRA, the frozen baseline and the full fine-tuning ablation |
| Methods | came from my önlab: the cleaned data, the grouped and session splits, model selection on validation macro-F1, intervals over recordings | applied them to the AST setting |
| Code (`src/`, `app/`, `tests/`, `scripts/`) | read it and approved each step | wrote it and fixed the errors that came up |
| Experiments | ran on my laptop GPU | started and monitored the runs |
| Analysis and documents | read all documents, checked the key results (below) | wrote the analysis, the figures and the first drafts |

## What I checked myself

- I read README.md, DATA.md, EVALUATION.md and the code in `src/` and `app/`.
- I ran the Streamlit app myself and tried held-out test clips.
- I checked the main results against the output files, following [docs/result_checks.md](docs/result_checks.md):
  - the test macro-F1 of every model, in `results/summary.csv` and `results/comparison_grouped.csv`;
  - the paired LoRA − frozen difference, in `results/paired_grouped.csv`;
  - the main and session split contrast, in `results/comparison_main.csv` and `results/comparison_session.csv`;
  - trained parameters and GPU memory, in the saved models' `labels.json`;
  - the largest confusion (pilot whale → pantropical spotted dolphin), in `results/confused_pairs_grouped.csv`;
  - one failure case in the app (a 1961 striped dolphin clip called common dolphin).
- I did not re-check every number or every line of the analysis code by hand. The numbers not listed above
  come from the scripts in `src/` and the files in `results/`, which anyone can regenerate (README.md).
- Before submitting, I asked Claude Code to trace every number and statement in the documents back to the
  result files and the code. It recomputed them, softened the sentences the data did not support, and
  tested two explanations with new scripts (`scripts/check_short_input.py`, `scripts/check_band_limit.py`).
  One of them, the sample-rate shortcut for the gray whale, turned out to be wrong, and EVALUATION.md now
  says so.

## Earlier work and data

- The data cleaning code and the reference models (EfficientNet-B0, Perch 2.0) are from my önlab project,
  written before this homework and linked in DATA.md. Their predictions are used only as labelled
  reference points.
- No AI-generated data is used: all training and test data are real Watkins recordings. The files in
  `samples/` are synthetic tones made by a script, only for trying the app.
