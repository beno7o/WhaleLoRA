# Evaluation

**Question.** Does adapting the pre-trained Audio Spectrogram Transformer (AST) with LoRA help it name the
species in **recordings it never heard during training**? It is compared with a frozen AST plus a linear probe
(baseline), full fine-tuning of all weights (ablation), and two models from my önlab project as reference
points.

**Short answer.** No, not on unseen recordings. LoRA reaches about the same macro-F1 as the frozen baseline
(0.484 vs 0.499; paired difference −0.006, 95 % interval −0.047 to +0.044). LoRA is clearly better only when
clips from the test recordings were also in training (main split: +0.050), which suggests that its extra
capacity mostly learns the recordings rather than the species. Against full fine-tuning, LoRA wins on cost:
it trains 0.37 % of the weights, uses 36 % less GPU memory and saves a 1.3 MB file instead of 343 MB. It
also scores somewhat higher (+0.043), but that interval (−0.016 to +0.096) includes zero. The fine-tuned
models are overconfident, which makes the app's low-confidence warning much weaker with LoRA than with the
frozen model.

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
| EfficientNet-B0 (önlab) | all weights, ImageNet start, 44 kHz log-mel of the first 4.65 s, 3 seeds | trained in my önlab on the same split CSVs; predictions reused here |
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

- The three AST variants do not separate on macro-F1. Most species (23 of 34) have only 1–2 test
  recordings, so differences under about 0.05 cannot be resolved.
- LoRA's mean accuracy is a little higher than the frozen model's (0.731 vs 0.712), but seed 42 alone is
  level with it (0.715), so this is within the spread between seeds.
- Perch 2.0 is the best model here. It is pre-trained on animal sounds, which may matter more than how
  AST is adapted, but Perch also differs in architecture, input and sample rate, so this comparison cannot
  isolate the reason.

### Per seed and training curves

| Run | Best epoch | Val macro-F1 | Test accuracy | Test macro-F1 | Training time |
| --- | --- | --- | --- | --- | --- |
| LoRA seed 42 | 6 | 0.346 | 0.715 | 0.493 | 52 min ¹ |
| LoRA seed 43 | 6 | 0.336 | 0.755 | 0.489 | 32 min |
| LoRA seed 44 | 9 | 0.363 | 0.723 | 0.470 | 35 min |
| Full fine-tune seed 42 | 1 | 0.354 | 0.678 | 0.450 | 17 min (stopped after epoch 4) |
| Frozen + LR | – | 0.315 | 0.712 | 0.499 | 5 min |

¹ The first four epochs of seed 42 took 7–10 min each instead of 3.4 min, while the laptop was also used
for other work (the likely reason). The other runs show the normal speed.

![Validation loss and macro-F1 per epoch](results/figures/training_curves_grouped.png)

- **Overfitting.** The training loss falls below 0.01 by epoch 5 for LoRA and by epoch 4 for full
  fine-tuning, while the validation loss is lowest at epoch 1 or 2 and higher afterwards. The models fit
  the training clips almost perfectly but get worse on new recordings. Full fine-tuning was best after its
  first epoch.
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
fits in 5.0 GB and an epoch takes only 20 % longer than with LoRA, because LoRA still has to run the
forward and backward pass through the whole backbone. In this project LoRA saves memory and storage (one
1.3 MB file per adapted model instead of 343 MB), and in this run it held up better than full fine-tuning
(best epoch 6–9 instead of 1; test macro-F1 +0.043, not certain). It does not save much time, and it does
not beat the frozen baseline on unseen recordings.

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

LoRA helps where the test recordings were heard in training, and stops helping, or slightly hurts, when
they were not (one seed per split). This suggests that its extra capacity goes mostly into
recording-specific cues (such as the hydrophone, background noise or the individual animals) rather than
into species features that transfer; the comparison shows the pattern, not which cues. A random clip
split, which my specification originally planned, would have reported 0.98 and the opposite conclusion.
Scores fall for every model from main to grouped to session; Perch 2.0 falls least (0.92 → 0.38, against
0.93 → 0.29 for the frozen AST and 0.98 → 0.24 for LoRA).

Figures for the other splits: `results/figures/comparison_{main,session}.png`.

## Latency and cost

Time per clip from file to probabilities (read file, 5.12 s window, features, model). GPU: 200 test clips
after 5 warm-up clips. CPU: 50 clips, PyTorch default threads.

| Model | GPU median | GPU p95 | GPU model step only (median) | CPU median | CPU p95 |
| --- | --- | --- | --- | --- | --- |
| AST frozen + LR | 36.9 ms ² | 67.3 ms ² | 18.5 ms | 244 ms | 632 ms |
| AST + LoRA (seed 42) | 21.9 ms | 31.1 ms | 17.2 ms | 250 ms | 598 ms |
| AST full fine-tune | 16.9 ms | 24.5 ms | 13.3 ms | 234 ms | 593 ms |

² The frozen model was measured first. Its median file read took 17 ms against 2 ms for the later models,
most likely because its files were read cold from the external drive. Its model step (18.5 ms) is close to
LoRA's (17.2 ms).

- All three variants run the same AST backbone, so their speed is the same within a few ms. LoRA's model
  step is about 4 ms slower than full fine-tuning's on the GPU, most likely because the adapters are kept as separate
  layers. Merging them into the weights (`merge_and_unload` in PEFT) should remove that difference; this was
  not tried, and the app does not do it.
- On CPU a clip takes about a quarter of a second, which is fine for the app. A long upload is cut into
  5.12 s windows, so a 60 s recording (12 windows) should take about 3 s on CPU (estimated, not measured).
- **Cost:** everything ran locally, with no cloud or API costs. Training time for the main experiments
  (grouped split): 2.3 h, plus a few minutes of evaluation; 0.9 h for the other two splits. Building the
  feature cache took 3.5 min.

## Confidence and the app's low-confidence warning

The app warns when the top probability is below 0.5. How useful is that warning?

| Model | Clips warned | Accuracy without warning | Accuracy with warning | Errors that get a warning | Errors with probability ≥ 0.9 |
| --- | --- | --- | --- | --- | --- |
| AST frozen + LR | 19 % | 0.81 | 0.30 | **46 %** | 25 of 592 |
| AST + LoRA seed 42 | 3 % | 0.73 | 0.27 | 7 % | 270 of 587 |
| AST + LoRA seed 43 | 4 % | 0.78 | 0.17 | 14 % | 170 of 504 |
| AST + LoRA seed 44 | 4 % | 0.75 | 0.20 | 13 % | 217 of 569 |
| AST full fine-tune | 13 % | 0.73 | 0.34 | 26 % | 150 of 662 |

When the warning appears, it is justified: those clips are only 17–34 % correct. But with LoRA it almost
never appears: 34–46 % of LoRA's wrong answers (depending on the seed) come with a probability of 0.9 or
more. The likely reason is the training loss near zero, which pushes the outputs towards 0 and 1. The
frozen model, a strongly regularised linear probe (C = 0.03), is far less overconfident: 25 of its 592
errors (4 %) reach 0.9. Temperature scaling fitted on the validation set would be the standard fix. It is
not done here, and it is the first thing I would add.

## Failure analysis

Failure cases come from LoRA seed 42 (the app's model); EfficientNet numbers per tape are from its seed 42.
`results/confused_pairs_grouped.csv` lists every confusion, and `results/confident_errors_grouped.csv` the
most confident errors.

**1. Species with a single training recording are rarely recognised.** The grouped split needs at least 3
tapes per species (one each for training, validation and test), so 10 of the 34 species end up with a
single training tape (8 of them have only 3 tapes). Every model does poorly on them (mean F1 0.12–0.30), and the more
training recordings a species has, the better its score (Spearman ρ = 0.56 for LoRA):

| Training recordings per species | Species | Frozen + LR | Full FT | LoRA | EfficientNet (önlab) | Perch (önlab) |
| --- | --- | --- | --- | --- | --- | --- |
| 1 | 10 | 0.20 | 0.12 | 0.13 | 0.30 | 0.25 |
| 2 | 4 | 0.51 | 0.34 | 0.46 | 0.41 | 0.67 |
| 3–4 | 8 | 0.53 | 0.55 | 0.56 | 0.49 | 0.57 |
| 5 or more | 12 | 0.72 | 0.69 | 0.74 | 0.66 | 0.73 |

Example: the Atlantic spotted dolphin has 183 training clips, all from one 1961 tape, and 7 test clips from
a 1972 tape. All 7 are wrong for every model, every seed included (LoRA seed 42 says false killer whale 3 times,
white-beaked dolphin 3 times, killer whale once). With
one tape, the species and that tape's recording conditions always come together in training, so the model
has no way to separate them. These 10 species hold only 3.8 % of the test clips but 10 of the 34 terms of
macro-F1: without them, LoRA seed 42 would have a macro-F1 of 0.66 instead of 0.49, while its accuracy
barely changes (0.73 instead of 0.72). This is a large part of the gap between macro-F1 (about 0.5) and
accuracy (above 0.7).

**2. Short-finned pilot whale → pantropical spotted dolphin (93 of 131 test clips, mean confidence
0.86).** All 131 pilot whale test clips come from one tape (94009, 1994, 80 kHz). The neighbouring
training tape 94008 (also 1994, also 80 kHz) holds both species: 198 pantropical spotted dolphin clips and
96 pilot whale clips. On these tapes the recording conditions cannot separate the two species, and the
model mostly picks the spotted dolphin. That is a reading of the numbers, not a tested cause; the calls
may also be similar, and the WHOI metadata that could say more is offline. The önlab models do no better
on this tape: EfficientNet gets 1 % of the pilot whale clips right (it says spinner dolphin), Perch 28 %.
Fraser's dolphin clips on the same test tape are all wrong as well (0 of 39).

**3. Striped dolphin → common dolphin or sperm whale (87 of 88 test clips wrong).** On the two 1961 test
tapes (61024, 61029; 27 clips), the median clip has 40–51 % of its power above 8 kHz, which AST never
hears. The two reference models that do hear those frequencies get many of these clips right:
EfficientNet (44 kHz) 81 %, Perch (32 kHz) 52 %. All three AST models get 0 or 1 of the 27; LoRA calls 21
of them common dolphin (mean confidence 0.91). This fits the lost high frequencies, but it is not a
controlled test, because the reference models also differ from AST in other ways. The 1958 tape (58011,
59 clips) is a different problem: LoRA calls 51 of its clips sperm whale (mean confidence 0.93), and
EfficientNet fails on that tape too (it says white-beaked dolphin), so missing frequencies do not explain
it.

**4. Gray whale → humpback whale (all 10 test clips, mean confidence 0.93): a guess that a test
disproved.** The only gray whale training tape (1967) was digitised at 640 Hz (12 clips) or 2 kHz (4 clips),
so its audio stops at 320 Hz or 1 kHz; the test tape (1999, 3.4 kHz) stops at 1.7 kHz. My first guess was
a sample rate shortcut, which my önlab notes also suspected: the model might recognise the gray whale by
where the spectrogram goes empty. `scripts/check_band_limit.py` tests this. It cuts the test clips of five
baleen whales to the training tape's limits and runs LoRA seed 42 again
([results/band_limit_check.csv](results/band_limit_check.csv)):

| Test clips | Said "gray whale": original / cut to 1 kHz / cut to 320 Hz | Correct: original / 1 kHz / 320 Hz |
| --- | --- | --- |
| Gray whale (10) | 0 / 0 / 10 % | 0 / 0 / 10 % |
| Humpback (93) | 0 / 11 / 3 % | 74 / 82 / 4 % |
| Fin whale (85) | 0 / 1 / 0 % | 99 / 96 / 100 % |
| Northern right whale (73) | 0 / 10 / 5 % | 84 / 38 / 0 % |
| Bowhead (115) | 0 / 0 / 0 % | 100 / 10 / 54 % |

Cut to the training tape's limits, the gray whale clips are still not called gray whale (1 of 10 at
320 Hz), and other whales cut the same way rarely are (at most 11 %). So the band limit alone is not the
cue, and my guess was wrong. The cause stays open; the likeliest is case 1 (16 training clips from one
tape), although EfficientNet (önlab), trained on the same split, gets 8 of the 10 right.
The test also shows that the model needs more than the lowest frequencies for bowhead and right whales:
cut to 1 kHz, they are recognised far less often (100 → 10 % and 84 → 38 %), while fin whales are not
affected.

**5. Overall, the 16 kHz input is not the main limit.** Grouping test clips by the share of their power
above 8 kHz:

![Accuracy by high-frequency share](results/figures/hf_grouped.png)

| Share of power above 8 kHz | Clips | Frozen + LR | Full FT | LoRA | EfficientNet, 44 kHz (önlab) | Perch, 32 kHz (önlab) |
| --- | --- | --- | --- | --- | --- | --- |
| under 5 % | 1,017 | 0.82 | 0.78 | 0.84 | 0.72 | 0.85 |
| 5–30 % | 680 | 0.67 | 0.64 | 0.65 | 0.61 | 0.64 |
| over 30 % | 360 | 0.50 | 0.45 | 0.57 | 0.58 | 0.52 |

Accuracy falls as the high-frequency share grows, also for EfficientNet and Perch, which do hear those
frequencies: from the lowest to the highest group, LoRA drops from 0.84 to 0.57, Perch from 0.85 to 0.52
and EfficientNet from 0.72 to 0.58. LoRA is as good as EfficientNet on the over-30 % group. The
high-frequency clips are 77 % dolphin species (species named dolphin or porpoise; 11 % in the under-5 %
group), and dolphins are harder than the other species for every model (mean F1 per species 0.31–0.42,
against 0.53–0.63). So the 16 kHz input costs accuracy on specific tapes (case 3), but the
data do not show a general penalty.

## Limitations

- **Clean, curated clips.** Each Watkins clip contains one identified animal; there are no empty, noisy or
  unknown recordings and no "no animal" class. Real monitoring data would score lower. The noise and
  "no animal" test from the specification's optional list was not done.
- **Small test and validation sets.** Most species have 1–2 test recordings, so the 95 % intervals are
  about 0.2 wide and the validation set is a noisy guide for choices.
- **The shortened input changes the pre-trained model somewhat.** On 200 test clips, AST's AudioSet scores
  for the 5.12 s input correlate at 0.92 with the original 10.24 s input, but the top AudioSet class agrees
  for only 48 % of the clips ([results/short_input_check.json](results/short_input_check.json)). The frozen
  baseline might do a little better with the full input; this was not tested.
- **One setting per model.** LoRA rank, learning rate and the full fine-tuning learning rate were set once
  and not tuned. Full fine-tuning and the contrast runs on the main and session splits have one seed.
- **First window only.** Training and test use the first 5.12 s of each clip (88 % of clips are no longer
  than that anyway). The app averages over windows for longer files; that path is covered by tests but
  not by the evaluation.
- **References are not identical setups.** The önlab models use other sample rates and input pipelines.
  They are labelled "(önlab)" and are shown for context, not as baselines built for this project.
- **Labels cannot be re-checked** while the WHOI site is offline (see DATA.md).

## Reproduce

```bash
bash scripts/run_experiments.sh          # all models and splits, evaluation, analysis (about 3.5 h)
```

Two checks behind statements above (they need the Watkins audio; a few minutes each):

```bash
python scripts/check_short_input.py      # 5.12 s vs 10.24 s input → results/short_input_check.json
python scripts/check_band_limit.py       # failure case 4 → results/band_limit_check.csv
```

Outputs: `results/summary.csv` (one row per run), `results/<run>/` (metrics, predictions, confusion
matrix, per-species report), `results/*_<split>.csv` (comparison, paired differences, per-species F1,
confused pairs, confident errors, high-frequency accuracy) and `results/figures/`. Training logs are in
`logs/` and MLflow.
