# Demo video

Link: **TODO, add before submitting** (3–5 minutes, English, viewable without sign-in)

Outline:

1. **Problem (0:00–0:30).** Passive acoustic monitoring, too many recordings to label; Watkins, 34 species;
   why the test uses recordings the model never heard.
2. **Architecture and new framework (0:30–1:30).** The diagram in `docs/architecture.md`: 5.12 s
   log-mel → AST with LoRA adapters (PEFT, 0.37 % of the weights) → 34-species head; the frozen baseline and
   full fine-tuning; MLflow run list.
3. **Live demo (1:30–3:00).** `streamlit run app/streamlit_app.py`:
   - a held-out killer whale clip, recognised;
   - a held-out striped dolphin clip recorded at 81.9 kHz (`61024003.wav`): wrong, probably because
     everything above 8 kHz is cut off (failure case 3);
   - an edge case: an empty or non-audio file gives an error message, not a guess;
   - the per-window table on a longer recording.
4. **Results (3:00–4:00).** `results/figures/comparison_grouped.png` and the three-split table: LoRA
   equals the frozen baseline on unseen recordings, wins only on seen ones, beats full fine-tuning on cost;
   overconfidence and the warning.
5. **Reflection (4:00–4:30).** What worked (honest split, LoRA efficiency), what did not (no gain over the
   frozen model, overconfidence), what next (temperature scaling, domain pre-training like Perch, noise
   test).
