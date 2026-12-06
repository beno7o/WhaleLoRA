# WhaleLoRA: marine mammal sounds with a LoRA-adapted Audio Spectrogram Transformer

AI Technologies homework, BME MSc AI. Máté Benedek Lovas (CSY0C9).

Passive acoustic monitoring records far more underwater sound than experts can label. WhaleLoRA takes a
recording and names the marine mammal species calling in it (34 species of the Watkins Marine Mammal
Sound Database). It adapts a pre-trained **Audio Spectrogram Transformer (AST)** with **LoRA** (PEFT): only
about 0.4 % of the weights are trained. It is evaluated on **recordings the model never heard in
training**, the honest test for this dataset, against a frozen-AST baseline, full fine-tuning, and the
EfficientNet and Perch 2.0 models from my önlab project.

<!-- RESULTS -->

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

## Run the app with a trained model

```bash
streamlit run app/streamlit_app.py
```

Upload a WAV, FLAC or OGG file. The app shows the top 3 species with probabilities, a spectrogram, a
per-window table for long recordings, and a warning when the top probability is below
`LOW_CONFIDENCE` (default 0.5). Empty, unreadable, silent or too short files get an error message
instead of a guess. Command-line version:

```bash
python -m src.predict recording.wav --model models/lora_grouped_s42
```

The app loads `APP_MODEL_DIR` (default `models/lora_grouped_s42`). Model weights are not in git (LoRA
adapter 4 MB, but it needs the 346 MB base model); train one as below.

## Reproduce the results

```bash
python scripts/download_watkins.py               # 6.7 GB audio → $WATKINS_ROOT/raw (or --check-only)
python -m src.data --build-cache                 # 14,098 clips → 512×128 log-mel features, about 10 min
python -m src.baseline_frozen --split grouped    # frozen AST + logistic regression
python -m src.train --split grouped --method lora --seed 42    # also seeds 43, 44
python -m src.train --split grouped --method full --seed 42    # ablation
python -m src.evaluate models/frozen_grouped models/lora_grouped_s42 models/lora_grouped_s43 models/lora_grouped_s44 models/full_grouped_s42 --cpu-latency 50
python -m src.analysis --split grouped           # intervals, failure cases, figures → results/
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
| `tests/` | smoke tests: audio checks, model shapes, LoRA, inference, CLI errors |
| `scripts/download_watkins.py` | audio download and check |
| `data/splits/`, `data/reference_onlab/` | split CSVs and önlab reference predictions |
| `results/` | metrics, predictions, figures of every evaluated model |
| [DATA.md](DATA.md), [EVALUATION.md](EVALUATION.md), [AI_USAGE.md](AI_USAGE.md), [VIDEO.md](VIDEO.md) | required documents |
| [specification.md](specification.md) | the approved specification (changes listed below) |

## Technologies

| Technology | Origin | Role |
| --- | --- | --- |
| **PEFT (LoRA)** | **new** | rank-8 adapters on AST's attention query and value projections; the trained model is the 4 MB adapter + head |
| **MLflow** | **new** (second) | every training run's settings, per-epoch metrics and files (`mlflow.db`) |
| PyTorch | course | training loop, mixed precision, inference |
| Hugging Face `transformers` | course | pre-trained AST and its feature extractor |
| scikit-learn | course | frozen-AST probe, metrics |
| Streamlit | course | app |

## Changes from the specification

<!-- CHANGES -->

## Relation to my önlab project

The Watkins cleaning, the splits and the EfficientNet / Perch 2.0 reference models come from my önálló
labor project ([GitHub](https://github.com/beno7o/Deep-Learning-for-Generalizable-Cetacean-Bioacoustic-Monitoring)),
which asks how models generalise across recordings and datasets. Everything about AST, LoRA, the app and
this evaluation is new work for this course. Reference numbers are always labelled "(önlab)".
