# Result checks

The key numbers of [EVALUATION.md](../EVALUATION.md) and the file each one comes from, so they can be
checked by hand without rerunning anything. GitHub shows the CSV files as tables.

| # | What | File | Expected |
| --- | --- | --- | --- |
| 1 | Test macro-F1 of every grouped run (`f1_macro` column) | [results/summary.csv](../results/summary.csv) | frozen_grouped 0.499, full_grouped_s42 0.450, lora_grouped_s42 0.493, s43 0.489, s44 0.470 |
| 2 | Mean over seeds and the önlab references | [results/comparison_grouped.csv](../results/comparison_grouped.csv) | AST + LoRA 0.484 (std 0.010), Perch 2.0 + LR 0.543 |
| 3 | LoRA − frozen, paired (first row) | [results/paired_grouped.csv](../results/paired_grouped.csv) | −0.006, interval −0.047 to 0.044 |
| 4 | Seen recordings vs unseen sessions | [results/comparison_main.csv](../results/comparison_main.csv), [results/comparison_session.csv](../results/comparison_session.csv) | main: LoRA 0.983, frozen 0.933; session: LoRA 0.244, frozen 0.286 |
| 5 | Trained parameters and peak GPU memory (`trainable_params`, `peak_gpu_mb`) | [models/lora_grouped_s42/labels.json](../models/lora_grouped_s42/labels.json), [models/full_grouped_s42/labels.json](../models/full_grouped_s42/labels.json) | LoRA 322,594 and about 3,181 MB; full 85,744,930 and about 4,984 MB |
| 6 | Largest confusion (first row) | [results/confused_pairs_grouped.csv](../results/confused_pairs_grouped.csv) | Short_Finned(Pacific)PilotWhale → PantropicalSpottedDolphin, 93 clips, 1 recording |
| 7 | A failure case in the app | `streamlit run app/streamlit_app.py`, "Held-out test clip", StripedDolphin, `61024003.wav` (needs the Watkins audio) | predicted CommonDolphin |
