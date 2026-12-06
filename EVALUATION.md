# Evaluation

**Question.** Does adapting the pre-trained Audio Spectrogram Transformer (AST) with LoRA help it name the
species in **recordings it never heard during training**? It is compared with a frozen AST plus a linear probe
(baseline), full fine-tuning of all weights (ablation), and two models from my önlab project as reference
points.

**Short answer.** No, not on unseen recordings. LoRA reaches the same macro-F1 as the frozen baseline (0.484
vs 0.499; paired difference −0.006, 95 % interval −0.047 to +0.044). LoRA is clearly better only when clips
from the test recordings were also in training (main split: +0.050). There the extra capacity learns the
recordings rather than the species. LoRA does beat full fine-tuning, on cost more than on accuracy: it trains
0.37 % of the weights, uses 36 % less GPU memory and saves a 1.3 MB file instead of 343 MB, and it loses
less accuracy to overfitting (+0.043, interval −0.016 to +0.096). The fine-tuned models are also badly
overconfident, which makes the app's low-confidence warning much weaker with LoRA than with the frozen
model.

## Setup

| | |
| --- | --- |
| Data | Watkins Marine Mammal Sound Database, cleaned (see [DATA.md](DATA.md)) |
| Test set | **grouped split**: 2,057 clips, 34 species, 77 recordings (tapes). Every tape is entirely in train, validation or test, so no test recording was heard in training. Used once, for the numbers below. |
| Validation set | 2,102 clips, 78 recordings. Used for early stopping, picking the epoch and the probe's C. |
| Input | first 5.12 s of each clip, 16 kHz, 128-bin log-mel, AudioSet normalisation |
| Main metric | macro-F1 over the 34 test species (rare species count as much as common ones); accuracy as well |
| Uncertainty | 95 % intervals from 1,000 bootstrap resamples of **whole test recordings**, because clips of one tape are not independent. Paired differences use the same resamples for both models. LoRA has 3 seeds (mean ± standard deviation); the intervals use seed 42. |
| Hardware | laptop, Intel Core i7-14650HX, 16 GB RAM, NVIDIA RTX 5050 Laptop GPU (8 GB) |

| Model | What is trained | Settings |
| --- | --- | --- |
| **AST frozen + LR** (baseline) | logistic regression on AST's pooled 768-d embedding (26 k parameters) | standardised features, balanced class weights, C from 0.001–10 chosen on validation (C = 0.03) |
| **AST + LoRA** | rank-8 adapters on the attention query and value projections + new 34-class head: 322,594 of 86.1 M weights (0.37 %) | α 16, dropout 0.1, lr 1e-3 |
| **AST full fine-tune** (ablation) | all 85.7 M weights | lr 3e-5 |
| EfficientNet-B0 (önlab) | all weights, ImageNet start, 44 kHz log-mel of the first ~5 s, 3 seeds | trained in my önlab on the same split CSVs; predictions reused here |
| Perch 2.0 + LR (önlab) | logistic regression on Perch 2.0 embeddings of the first 5 s window (32 kHz); Perch is pre-trained on bioacoustic data | same |

Both trained AST models: batch 16, AdamW (weight decay 0.01), cosine schedule with 10 % warm-up, bf16
mixed precision, class-weighted cross-entropy, at most 10 epochs, early stopping after 3 epochs without a
better validation macro-F1. These settings were fixed before training and not tuned; only the epoch and C
were chosen, on validation. Every run is logged in MLflow (`mlflow.db`).

## Results on unseen recordings (grouped split)

![Test macro-F1 with 95 % intervals](results/figures/comparison_grouped.png)

| Model | Seeds | Test accuracy | Test macro-F1 | 95 % interval |
| --- | --- | --- | --- | --- |
| AST frozen + LR | 1 | 0.712 | **0.499** | 0.423–0.621 |
| AST + LoRA | 3 | **0.731** ± 0.017 | 0.484 ± 0.010 | 0.408–0.639 |
| AST full fine-tune | 1 | 0.678 | 0.450 | 0.377–0.574 |
| EfficientNet-B0 (önlab) | 3 | 0.658 ± 0.005 | 0.484 ± 0.014 | 0.399–0.635 |
| Perch 2.0 + LR (önlab) | 1 | 0.722 | **0.543** | 0.476–0.670 |

Paired differences in macro-F1 (AST + LoRA seed 42 minus the other model, same bootstrap resamples):

| Comparison | Difference | 95 % interval | Reading |
| --- | --- | --- | --- |
| LoRA − frozen + LR | −0.006 | −0.047 to +0.044 | no difference |
| LoRA − full fine-tune | +0.043 | −0.016 to +0.096 | probably better, not certain |
| LoRA − EfficientNet-B0 (önlab) | +0.019 | −0.068 to +0.083 | no difference |
| LoRA − Perch 2.0 + LR (önlab) | −0.050 | −0.104 to −0.000 | Perch better, just at the edge |

- The three AST variants do not separate on macro-F1. With 1–2 test recordings per species, differences
  under about 0.05 cannot be resolved.
- LoRA's mean accuracy is a little higher than the frozen model's (0.731 vs 0.712), but seed 42 alone is
  level with it (0.715), so this is within the spread between seeds.
- Perch 2.0, pre-trained on animal sounds, is the best model here: domain pre-training matters more than
  how AST is adapted.

### Per seed and training curves

| Run | Best epoch | Val macro-F1 | Test accuracy | Test macro-F1 | Training time |
| --- | --- | --- | --- | --- | --- |
| LoRA seed 42 | 6 | 0.346 | 0.715 | 0.493 | 52 min ¹ |
| LoRA seed 43 | 6 | 0.336 | 0.755 | 0.489 | 32 min |
| LoRA seed 44 | 9 | 0.363 | 0.723 | 0.470 | 35 min |
| Full fine-tune seed 42 | 1 | 0.354 | 0.678 | 0.450 | 17 min (stopped after epoch 4) |
| Frozen + LR | – | 0.315 | 0.712 | 0.499 | 5 min |

¹ The first four epochs of seed 42 took 7–10 min each instead of 3.4 min, while the laptop was also used
for other work. The other runs show the normal speed.

![Validation loss and macro-F1 per epoch](results/figures/training_curves_grouped.png)

- **Overfitting.** The training loss falls below 0.01 by epoch 5 for LoRA and by epoch 4 for full
  fine-tuning, while the validation loss rises from epoch 1–2 on. The models memorise the training
  recordings. Full fine-tuning was best after its first epoch.
- **Validation does not rank models like the test set.** Seed 44 had the best validation score and the
  lowest LoRA test score, and full fine-tuning was second on validation and last on test. The validation
  set is as small as the test set (78 recordings), so choices made on it are noisy too.
- The three LoRA seeds give the same prediction for 73.5 % of the test clips.

## Baseline and ablation: what LoRA buys

| | Frozen + LR | **LoRA** | Full fine-tune |
| --- | --- | --- | --- |
| Trained parameters | 26 k | 323 k (0.37 %) | 85.7 M (100 %) |
| Saved model | 125 KB probe (+ 346 MB base model) | 1.3 MB adapter + head (+ base model) | 343 MB |
| Peak GPU memory in training (batch 16, bf16) | – | 3.2 GB | 5.0 GB |
| Time per epoch (normal speed) | – | 3.4 min | 4.0 min |
| Test macro-F1 (grouped) | 0.499 | 0.484 | 0.450 |

The specification said full fine-tuning would be "slow and tight on my 8 GB laptop GPU". That was wrong: it
fits in 5.0 GB and an epoch takes only 20 % longer than with LoRA, because the forward and backward pass
through the frozen backbone still has to run. In this project LoRA saves memory and storage (one 1.3 MB
file per adapted model instead of 343 MB), and it overfits less than full fine-tuning. It does not save
much time, and it does not beat the frozen baseline on unseen recordings.

## Seen vs unseen recordings (all three splits)

To see where LoRA's extra capacity goes, the frozen baseline and LoRA (seed 42) were also trained and
tested on the other two splits ([DATA.md](DATA.md)). On the **main** split, clips are split at random, so
other clips from the test recordings are in training. On the **session** split, neighbouring tapes of the
same year and species are kept together, which is stricter than grouped.

| Test macro-F1 | main (seen recordings, 44 species) | grouped (unseen recordings, 34) | session (unseen sessions, 26) |
| --- | --- | --- | --- |
| AST frozen + LR | 0.933 | 0.499 | 0.286 |
| AST + LoRA | **0.983** | 0.484 | 0.244 |
| EfficientNet-B0 (önlab) | 0.944 | 0.484 | 0.252 |
| Perch 2.0 + LR (önlab) | 0.924 | **0.543** | **0.380** |
| **LoRA − frozen** (95 % interval) | **+0.050** (+0.033 to +0.078) | −0.006 (−0.047 to +0.044) | −0.043 (−0.093 to −0.000) |

LoRA helps exactly where the test recordings were heard in training, and stops helping, or slightly hurts,
when they were not. Its extra capacity goes mostly into recording-specific cues (hydrophone, background
noise, sample rate, the individual animals) rather than into species features that transfer. A random clip
split, which my specification originally planned, would have reported 0.98 and the opposite conclusion.
Scores fall for every model from main to grouped to session; Perch 2.0 falls least.

Figures for the other splits: `results/figures/comparison_{main,session}.png`.

## Latency and cost

Time per clip from file to probabilities (read file, 5.12 s window, features, model). GPU: 200 test clips
after 5 warm-up clips. CPU: 50 clips, PyTorch default threads.

| Model | GPU median | GPU p95 | GPU model step only (median) | CPU median | CPU p95 |
| --- | --- | --- | --- | --- | --- |
| AST frozen + LR | 36.9 ms ² | 67.3 ms ² | 18.5 ms | 244 ms | 632 ms |
| AST + LoRA (seed 42) | 21.9 ms | 31.1 ms | 17.2 ms | 250 ms | 598 ms |
| AST full fine-tune | 16.9 ms | 24.5 ms | 13.3 ms | 234 ms | 593 ms |

² The frozen model was measured first, so its files came cold from the external drive (median read 17 ms,
against 2 ms for the later models). Its model step is as fast as the others.

- All three variants run the same AST backbone, so their speed is the same within a few ms. LoRA is about
  4 ms slower than full fine-tuning on the GPU, because the adapters are kept separate. Merging them into
  the weights (`merge_and_unload` in PEFT) would remove that difference; the app does not do it yet.
- On CPU a clip takes about a quarter of a second, which is fine for the app. A long upload is cut into
  5.12 s windows, so a 60 s recording (12 windows) should take about 3 s on CPU (estimated, not measured).
- **Cost:** everything ran locally, with no cloud or API costs. GPU time for the main experiments (grouped
  split): about 2.5 h, plus 1 h for the other two splits. Building the feature cache took 3.5 min.

## Confidence and the app's low-confidence warning

The app warns when the top probability is below 0.5. How useful is that warning?

| Model | Clips warned | Accuracy without warning | Accuracy with warning | Errors that get a warning | Errors with probability ≥ 0.9 |
| --- | --- | --- | --- | --- | --- |
| AST frozen + LR | 19 % | 0.81 | 0.30 | **46 %** | 25 of 592 |
| AST + LoRA seed 42 | 3 % | 0.73 | 0.27 | 7 % | 270 of 587 |
| AST + LoRA seed 43 | 4 % | 0.78 | 0.17 | 14 % | 170 of 504 |
| AST + LoRA seed 44 | 4 % | 0.75 | 0.20 | 13 % | 217 of 569 |
| AST full fine-tune | 13 % | 0.73 | 0.34 | 26 % | 150 of 662 |

When the warning appears, it is right: those clips are only 17–34 % correct. But with LoRA it almost never
appears. Nearly half of LoRA's wrong answers come with a probability of 0.9 or more, because a training
loss near zero pushes every output towards 1. The frozen model, which cannot memorise, is much better
calibrated. Temperature scaling fitted on the validation set would be the standard fix. It is not done
here, and it is the first thing I would add.

## Failure analysis

Failure cases come from LoRA seed 42 (the app's model). `results/confused_pairs_grouped.csv` lists every
confusion, and `results/confident_errors_grouped.csv` the most confident errors.

**1. Species with a single training recording are almost never recognised.** The grouped split needs 3
tapes per species, so 10 of the 34 species have exactly one training tape. Every model fails on them, and
the more training recordings a species has, the better the score (Spearman ρ = 0.56 for LoRA):

| Training recordings per species | Species | Frozen + LR | Full FT | LoRA | EfficientNet (önlab) | Perch (önlab) |
| --- | --- | --- | --- | --- | --- | --- |
| 1 | 10 | 0.20 | 0.12 | 0.13 | 0.30 | 0.25 |
| 2 | 4 | 0.51 | 0.34 | 0.46 | 0.41 | 0.67 |
| 3–4 | 8 | 0.53 | 0.55 | 0.56 | 0.49 | 0.57 |
| 5 or more | 12 | 0.72 | 0.69 | 0.74 | 0.66 | 0.73 |

Example: the Atlantic spotted dolphin has 183 training clips, all from one 1961 tape, and 7 test clips from
a 1972 tape. All 7 are wrong for every model (LoRA says false killer whale or white-beaked dolphin). With one tape the model cannot
tell the species apart from that tape's recording conditions. This is why macro-F1 sits near 0.5 while
accuracy is above 0.7.

**2. Short-finned pilot whale → pantropical spotted dolphin (93 of 131 test clips, mean confidence
0.86).** All 93 come from one test tape (94009, 1994, 80 kHz). In training, the 1994 tapes are mostly
pantropical spotted dolphin (198 clips), and the pilot whale training tapes are mostly from other years.
The model seems to match the recording conditions of 1994 rather than the calls. Whether those tapes come
from the same cruise cannot be checked, because the WHOI metadata is offline. The önlab models fail on
this tape as well (pilot whale F1 0.07 for EfficientNet, 0.25 for Perch). Fraser's dolphin clips on the
same tape are all wrong as well (0 of 39).

**3. Striped dolphin → common dolphin or sperm whale (87 of 88 test clips wrong).** This is where the
16 kHz input really hurts. On the two 1961 test tapes (61024, 61029), the median clip has 40–51 % of its
power above 8 kHz, which AST never hears. EfficientNet, with 44 kHz input, gets 69 % and 93 % of these clips
right; LoRA gets 0 % and 7 %, and calls 21 of the 27 clips common dolphin (mean confidence 0.91). The 1958
tape (58011, 59 clips) is a different problem: LoRA calls 51 of its clips sperm whale (mean confidence 0.93), but
EfficientNet fails on that tape too (white-beaked dolphin), so the missing frequencies are not the only
cause there.

**4. Gray whale → humpback whale (all 10 test clips, confidence 0.93).** The only gray whale training tape
(1967) was digitised at 640 Hz–2 kHz, so after resampling its spectrograms are empty above 0.3–1 kHz. The
test tape (1999) has a sample rate of 3.4 kHz, so it is empty above 1.7 kHz, which is closer to the
humpback training tapes (empty above 2.6–7.5 kHz). The model seems to use where the empty band starts,
which says more about the recording equipment than the species. My önlab notes suspected the same sample
rate shortcut. EfficientNet gets 8 of the 10 clips right.

**5. Overall, the 16 kHz input is not the main limit.** Grouping test clips by the share of their power
above 8 kHz:

![Accuracy by high-frequency share](results/figures/hf_grouped.png)

| Share of power above 8 kHz | Clips | Frozen + LR | Full FT | LoRA | EfficientNet, 44 kHz (önlab) | Perch, 32 kHz (önlab) |
| --- | --- | --- | --- | --- | --- | --- |
| under 5 % | 1,017 | 0.82 | 0.78 | 0.84 | 0.72 | 0.85 |
| 5–30 % | 680 | 0.67 | 0.64 | 0.65 | 0.61 | 0.64 |
| over 30 % | 360 | 0.50 | 0.45 | 0.57 | 0.58 | 0.52 |

Accuracy falls as the high-frequency share grows, but it falls the same way for EfficientNet and Perch,
which do hear those frequencies. LoRA is as good as EfficientNet on the over-30 % group. The
high-frequency clips are 77 % dolphin species (11 % in the under-5 % group), and dolphins are the hardest group
for every model. So the 16 kHz input costs accuracy on specific tapes (case 3), not across the board.

## Limitations

- **Clean, curated clips.** Each Watkins clip contains one identified animal; there are no empty, noisy or
  unknown recordings and no "no animal" class. Real monitoring data would score lower. The noise and
  "no animal" test from the specification's optional list was not done.
- **Small test and validation sets.** With 1–2 recordings per species, the intervals are wide (about ±0.1
  F1) and the validation set is a noisy guide for choices.
- **One setting per model.** LoRA rank, learning rate and the full fine-tuning learning rate were set once
  and not tuned. Full fine-tuning and the contrast runs on the main and session splits have one seed.
- **First window only.** Training and test use the first 5.12 s of each clip (87 % of clips are shorter
  than 4.65 s anyway). The app averages over windows for longer files; that path is covered by tests but
  not by the evaluation.
- **References are not identical setups.** The önlab models use other sample rates and input pipelines.
  They are labelled "(önlab)" and are shown for context, not as baselines built for this project.
- **Labels cannot be re-checked** while the WHOI site is offline (see DATA.md).

## Reproduce

```bash
bash scripts/run_experiments.sh          # all models and splits, evaluation, analysis (about 3.5 h)
```

Outputs: `results/summary.csv` (one row per run), `results/<run>/` (metrics, predictions, confusion
matrix, per-species report), `results/*_<split>.csv` (comparison, paired differences, per-species F1,
confused pairs, confident errors, high-frequency accuracy) and `results/figures/`. Training logs are in
`logs/` and MLflow.
