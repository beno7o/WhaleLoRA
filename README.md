# WhaleLoRA: marine mammal sounds with a LoRA-adapted Audio Spectrogram Transformer

AI Technologies homework, BME MSc AI. Máté Benedek Lovas (CSY0C9).

Passive acoustic monitoring records far more underwater sound than experts can label. WhaleLoRA takes a
recording and names the marine mammal species calling in it (34 species of the Watkins Marine Mammal
Sound Database). It adapts a pre-trained **Audio Spectrogram Transformer (AST)** with **LoRA** (PEFT): only
0.37 % of the weights are trained. It is evaluated on **recordings the model never heard in
training**, the honest test for this dataset, against a frozen-AST baseline, full fine-tuning, and the
EfficientNet and Perch 2.0 models from my önlab project.

## Results

Test set: 2,057 clips from 77 recordings (tapes) that no model heard in training, 34 species. Full method,
intervals, latency and failure cases in [EVALUATION.md](EVALUATION.md).

![Test macro-F1 with 95 % intervals](results/figures/comparison_grouped.png)

| Model | Trained weights | Test accuracy | Test macro-F1 (95 % interval) | GPU / CPU latency per clip (median) |
| --- | --- | --- | --- | --- |
| AST frozen + logistic regression (baseline) | 26 k | 0.712 | 0.499 (0.42–0.62) | 37 ms ¹ / 244 ms |
| **AST + LoRA** (3 seeds) | 323 k (0.37 %) | 0.731 ± 0.017 | 0.484 ± 0.010 (0.41–0.64) | 22 ms / 250 ms |
| AST full fine-tune (ablation) | 85.7 M | 0.678 | 0.450 (0.38–0.57) | 17 ms / 234 ms |
| EfficientNet-B0 (önlab reference) | all | 0.658 | 0.484 | – |
| Perch 2.0 + LR (önlab reference) | probe | 0.722 | 0.543 | – |

¹ measured first, most likely with its audio files read cold from disk; its model step alone (18 ms) is close to LoRA's (17 ms).

What I learned:

- **On unseen recordings, LoRA does not beat the frozen baseline** (paired difference −0.006, interval
  −0.047 to +0.044). It is clearly better only when clips from the test recordings were also in training
  (random split: 0.983 vs 0.933). This suggests that its extra capacity mostly learns the recordings, not
  the species.
- **LoRA is the cheaper way to fine-tune**: a score at least as good as full fine-tuning (+0.043, interval
  −0.016 to +0.096) with 0.37 % of the weights, 36 % less GPU memory (3.2 vs 5.0 GB) and a 1.3 MB file
  instead of 343 MB. It is not much faster.
- **Fine-tuned models are overconfident.** 34–46 % of LoRA's errors (depending on the seed) have a
  probability of 0.9 or more, so the app's low-confidence warning catches only 7–14 % of its errors,
  against 46 % for the frozen model.
- **Where it fails:** species with a single training recording (mean F1 0.13 for LoRA), a pilot whale
  test tape that no model handles well, and some dolphin tapes, probably because the 16 kHz input removes
  everything above 8 kHz. A suspected sample-rate shortcut (gray whale) was tested and not confirmed.

## Install

Python 3.12, Windows or Linux. A CUDA GPU is optional (inference runs on CPU; training on CPU is slow).

```bash
python -m venv .venv
.venv\Scripts\activate            # Linux: source .venv/bin/activate
# GPU (CUDA 12.8) build of PyTorch first; skip this line for CPU only:
pip install torch==2.11.0 torchaudio==2.11.0 --index-url https://download.pytorch.org/whl/cu128
pip install -r requirements.txt
copy .env.example .env            # Linux: cp; then set WATKINS_ROOT if the audio is elsewhere
```

The pre-trained AST (346 MB) is downloaded from Hugging Face on first use.

## Quick try (no dataset needed)

The trained LoRA adapter (`models/lora_grouped_s42`, 1.3 MB) and the frozen baseline
(`models/frozen_grouped`) are in the repository, so this works right after the install:

```bash
python -m src.predict samples/synthetic_upsweeps.wav samples/empty.wav
streamlit run app/streamlit_app.py      # then upload a file from samples/ or your own recording
```

The files in `samples/` are synthetic, because WHOI's terms do not allow reposting Watkins audio
([samples/README.md](samples/README.md)): one sound that runs the whole pipeline (three windows, a
low-confidence warning, as it is no real animal) and four broken files that must give an error message.

## Run the app with a trained model

```bash
streamlit run app/streamlit_app.py
```

Upload a WAV, FLAC or OGG file. The app shows the top 3 species with probabilities, a spectrogram, a
per-window table for long recordings, and a warning when the top probability is below
`LOW_CONFIDENCE` (default 0.5). Empty, unreadable, silent or too short files get an error message
instead of a guess. If the Watkins audio is on the machine, a second input mode picks clips from the
held-out test set and shows the true species and where the model ranked it. With LoRA models the warning
is rare, because they are overconfident (see EVALUATION.md). Command-line version:

```bash
python -m src.predict recording.wav --model models/lora_grouped_s42
```

The app loads `APP_MODEL_DIR` (default `models/lora_grouped_s42`). Of the trained weights, only this
adapter and the frozen probe are in git; the other runs keep their settings and training history in
`models/<run>/` and can be retrained as below (full fine-tuning would be a 343 MB file).

## Reproduce the results

After the download and the feature cache, `bash scripts/run_experiments.sh` runs every experiment below
in order (about 3.5 h on an RTX 5050 laptop GPU). Step by step:

```bash
python scripts/download_watkins.py               # 6.7 GB audio → $WATKINS_ROOT/raw (or --check-only)
python -m src.data --build-cache                 # 14,098 clips → 512×128 log-mel features, a few minutes
python -m src.baseline_frozen --split grouped    # frozen AST + logistic regression
python -m src.train --split grouped --method lora --seed 42    # also seeds 43, 44
python -m src.train --split grouped --method full --seed 42    # ablation
python -m src.evaluate models/frozen_grouped models/lora_grouped_s42 models/lora_grouped_s43 models/lora_grouped_s44 models/full_grouped_s42 --cpu-latency 50
python -m src.analysis --split grouped           # intervals, failure cases, figures → results/
# contrast on the other splits: frozen + LoRA seed 42 on main (and the same with session)
python -m src.baseline_frozen --split main && python -m src.train --split main --method lora --seed 42
python -m src.evaluate models/frozen_main models/lora_main_s42 --latency 0 && python -m src.analysis --split main
mlflow ui --backend-store-uri sqlite:///mlflow.db   # browse every training run
```

Tests (no data, download or GPU needed):

```bash
pytest
```

## Repository

| Path | Content |
| --- | --- |
| `src/` | code (module overview in [docs/architecture.md](docs/architecture.md)) |
| `app/streamlit_app.py` | web app |
| `tests/` | smoke tests: audio checks, model shapes, LoRA, inference, CLI errors, sample files |
| `models/` | the app's LoRA adapter and the frozen probe; settings and training history of every run |
| `samples/` | synthetic sample files ([samples/README.md](samples/README.md)) |
| `scripts/` | audio download and check, `run_experiments.sh`, the two checks in EVALUATION.md, sample maker |
| `data/splits/`, `data/reference_onlab/` | split CSVs and önlab reference predictions |
| `results/` | metrics, predictions, figures of every evaluated model |
| `logs/` | console output of every experiment run |
| [DATA.md](DATA.md), [EVALUATION.md](EVALUATION.md), [AI_USAGE.md](AI_USAGE.md), [VIDEO.md](VIDEO.md) | required documents |
| [specification.md](specification.md) | the approved specification (changes listed below) |

## Technologies

| Technology | Origin | Role |
| --- | --- | --- |
| **PEFT (LoRA)** | **new** | rank-8 adapters on AST's attention query and value projections; the trained model is the 1.3 MB adapter + head |
| **MLflow** | **new** (second) | every training run's settings, per-epoch metrics and files (`mlflow.db`) |
| PyTorch | course | training loop, mixed precision, inference |
| Hugging Face `transformers` | course | pre-trained AST and its feature extractor |
| scikit-learn | course | frozen-AST probe, metrics |
| Streamlit | course | app |

## Changes from the specification

| Specification | Now | Why |
| --- | --- | --- |
| random 70 / 15 / 15 split, 44 species | **grouped split by recording, 34 species** as the main test; the random split is reported as a contrast | my önlab project showed that clips of one tape share conditions, so a random split rewards recognising the tape. It does here too: 0.98 on the random split, 0.48 on unseen recordings. |
| EfficientNet-B0 trained in this project | EfficientNet-B0 and Perch 2.0 predictions from my önlab project on the same test clips, labelled as references; the in-project comparison is frozen AST vs LoRA vs **full fine-tuning (added)** | retraining the same EfficientNet would repeat önlab work; full fine-tuning answers the more useful question, what LoRA buys over updating every weight |
| AST's 10 s input | 5.12 s input (position embeddings cut to 512 frames) | 88 % of clips are no longer than 5.12 s; the sequence is halved (600 instead of 1,212 patches). On 200 test clips the AudioSet scores correlate at 0.92 with the original input, though the top AudioSet class agrees for only 48 % ([check](results/short_input_check.json)). |
| "full fine-tuning is slow and tight on 8 GB" | full fine-tuning fits in 5.0 GB and is only 20 % slower per epoch | measured; LoRA's real benefits here are memory and storage |
| LoRA trains "about 1 %" of the weights | 0.37 % (rank 8 on query and value) | measured |
| frozen AST with a linear head | logistic regression on the pooled embedding, C chosen on validation | same model class; a convex fit with no learning rate or epoch count to choose |
| a small audio sample in the repository | synthetic sample files and the trained adapter, so the app runs without the dataset | WHOI's terms forbid reposting Watkins audio |
| optional: MLflow | done (second new framework) | |
| optional: MobileNet, ResNet, BirdNET, noise test with a "no animal" class | not done | time; listed as limitations in EVALUATION.md |
| test set of about 2,300 clips | 2,057 clips, 77 recordings | follows from the grouped split |

## Relation to my önlab project

The Watkins cleaning, the splits and the EfficientNet / Perch 2.0 reference models come from my önálló
labor project ([GitHub](https://github.com/beno7o/Deep-Learning-for-Generalizable-Cetacean-Bioacoustic-Monitoring)),
which asks how models generalise across recordings and datasets. Everything about AST, LoRA, the app and
this evaluation is new work for this course. Reference numbers are always labelled "(önlab)".
