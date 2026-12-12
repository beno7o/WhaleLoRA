# Architecture

```mermaid
flowchart TB
    subgraph data["Data preparation (once)"]
        W[(Watkins audio<br/>raw/species/year/*.wav)] --> S[Split CSVs<br/>data/splits/grouped, main, session]
        S --> C["src.data --build-cache<br/>first 5.12 s → 16 kHz → 512×128 log-mel<br/>cache/features/features.npy"]
    end

    subgraph train["Training (src.train, src.baseline_frozen)"]
        C --> F["Frozen AST → 768-d embedding<br/>+ logistic regression (scikit-learn)"]
        C --> L["AST + LoRA adapters on query/value<br/>(PEFT) + new 34-species head"]
        C --> X["AST, all weights fine-tuned<br/>(ablation)"]
        L -. "params, per-epoch metrics, files" .-> M[(MLflow<br/>mlflow.db)]
        X -.-> M
        F -.-> M
        L --> SEL{"best epoch on<br/>validation macro-F1"}
        SEL --> MD[("models/&lt;run&gt;/<br/>adapter + head + labels.json")]
    end

    subgraph eval["Evaluation (src.evaluate, src.analysis)"]
        MD --> E["test set once: accuracy, macro-F1,<br/>per-species F1, confusion matrix,<br/>latency median / p95"]
        E --> A["bootstrap intervals over recordings,<br/>paired differences, failure cases,<br/>16 kHz check, önlab references"]
    end

    subgraph serve["Use (entry points)"]
        U[/"WAV / FLAC / OGG upload"/] --> V["src.audio: read, check,<br/>mono, resample to 16 kHz"]
        V --> WIN["5.12 s windows → log-mel"]
        WIN --> P["src.inference.Classifier<br/>(loads models/&lt;run&gt;)"]
        MD --> P
        P --> O["top-3 species, probabilities,<br/>low-confidence warning,<br/>per-window table"]
        O --> APP["Streamlit app<br/>app/streamlit_app.py"]
        O --> CLI["CLI<br/>python -m src.predict"]
    end
```

## Modules

| Module | Role |
| --- | --- |
| `src/config.py` | all paths and settings, from environment variables (`.env.example`) |
| `src/audio.py` | read audio, reject bad input (`AudioError`), mono, resample to 16 kHz, cut into 5.12 s windows |
| `src/model.py` | AST feature extractor, pre-trained AST with 512-frame input, LoRA wrapper (PEFT), embeddings |
| `src/data.py` | split CSVs, feature cache, PyTorch dataset |
| `src/train.py` | LoRA or full fine-tuning, model selection on validation macro-F1, MLflow logging |
| `src/baseline_frozen.py` | frozen AST + logistic regression baseline |
| `src/tracking.py` | MLflow wrapper (optional at run time) |
| `src/inference.py` | `Classifier`: loads any trained model folder, classifies features, audio or files |
| `src/evaluate.py` | test metrics, predictions, confusion matrix, latency |
| `src/analysis.py` | model comparison with intervals, failure cases, 16 kHz check, figures |
| `src/predict.py` | command-line entry point |
| `app/streamlit_app.py` | web entry point |

## Why the input is 5.12 s instead of AST's 10.24 s

AST splits the 128 × T log-mel image into 16 × 16 patches with stride 10, so 1024 frames give a
12 × 101 patch grid (1,212 tokens). Watkins clips are short (median 1.8 s; 88 % no longer than 5.12 s), so
most of a 10.24 s input would be padding. With 512 frames the grid is 12 × 50 (600 tokens): the
first 50 time columns of the pre-trained position embeddings are kept (`shorten_input`), which
halves the sequence length (and roughly the compute). The 5.12 s window is also close to the
first-window input of the önlab EfficientNet (4.65 s) and Perch 2.0 (5 s) models, so all models see about
the same part of each clip (sample rates and pipelines still differ). `scripts/check_short_input.py`
compares the shortened model with the original on real clips (EVALUATION.md, Limitations).
