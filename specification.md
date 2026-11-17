# WhaleLoRA: Marine Mammal Sound Classification with a LoRA-Adapted Audio Transformer

Máté Benedek Lovas (CSY0C9) - mlovas@edu.bme.hu

## Introduction

Passive acoustic monitoring produces far more underwater recordings than experts can label, so marine biologists need automatic species identification. I will classify marine mammal vocalizations from the Watkins Marine Mammal Sound Database (44 species) by fine-tuning a pretrained audio transformer with LoRA, and compare it against a standard CNN on mel spectrograms. The best model is served in a small Streamlit app.

## Main objectives

The system is aimed at marine researchers who want a quick species guess for a recording.

- Fine-tune a pretrained Audio Spectrogram Transformer (AST) on Watkins using LoRA (PEFT), training only a small fraction of its weights.
- Compare three models trained in this project on the same data split: an ImageNet-pretrained EfficientNet-B0 on mel spectrograms, a frozen AST with only a linear head, and the LoRA-adapted AST.
- Streamlit app: upload a WAV file and get the spectrogram, the top 3 species with confidence, and a "low confidence" warning for noise or unknown sounds.
- Handle errors: empty, corrupt, too short or wrong-format files, and a missing model checkpoint.

Optional extensions, if time allows:

- More models in the comparison: other common CNNs (MobileNetV3, ResNet) and embeddings from bioacoustic models (BirdNET, Perch 2.0) with a linear head.
- Experiment tracking with MLflow.
- A more realistic test: Watkins contains curated, high-quality clips with one animal each and no empty recordings, so it is easier than real monitoring data. I would add a "no animal" class from ambient ocean noise recordings, test the models on Watkins clips mixed with ocean noise at several signal-to-noise ratios, and, as a further step, test on a noisier field dataset.

Relation to other work: the Watkins dataset is also used in my Önálló labor project, which studies a different question (how models generalize across datasets and recording sites, with Perch embeddings). All models, code and results in this project are new work for this course.

## Data sources

| Source | URL | License | Size |
| --- | --- | --- | --- |
| Watkins Marine Mammal Sound Database, "Best of" cuts | https://whoicf2.whoi.edu/science/B/whalesounds/ | Free for personal and academic, non-commercial use with credit to WHOI and the New Bedford Whaling Museum | About 15,400 WAV clips, 44 species, a few GB |
| Pretrained AST checkpoint (`MIT/ast-finetuned-audioset-10-10-0.4593`) | https://huggingface.co/MIT/ast-finetuned-audioset-10-10-0.4593 | BSD-3-Clause | About 350 MB |

Preparation: a download script fetches the clips, and a fixed-seed stratified split divides them into 70% train, 15% validation and 15% test. For AST, audio is resampled to 16 kHz and cut or padded to the model's 10 s input. Class imbalance is handled with class weights. Audio is not committed, only the script and a small sample.

## Architecture

```mermaid
flowchart LR
    A[WAV upload] --> B[Validate and load audio]
    B --> C[Resample to 16 kHz, cut or pad]
    C --> D[AST feature extractor: log-mel spectrogram]
    D --> E[AST backbone + LoRA adapters]
    E --> F[Classification head, 44 species]
    F --> G[Top 3 species + confidence + low-confidence flag]
    G --> H[Streamlit UI]
    I[Training script] -->|saves adapter weights| E
```

Offline, a training script fine-tunes AST with LoRA and saves the small adapter weights. A separate evaluation script runs all three models on the test split. Online, the Streamlit app loads the best model and runs the inference pipeline above. Configuration (paths, model choice, confidence threshold) comes from environment variables.

## Used technologies

| Technology | Origin | Purpose in the project |
| --- | --- | --- |
| PyTorch, torchaudio | course | Training, inference, audio loading |
| Hugging Face `transformers` | course | Pretrained AST model and feature extractor |
| scikit-learn | course | Metrics, confusion matrix |
| Streamlit | course | Demo app |
| PEFT (LoRA) | new | Parameter-efficient fine-tuning of AST |

Why PEFT is essential: full fine-tuning of the 87M-parameter AST is slow and tight on my 8 GB laptop GPU, and a frozen backbone may not adapt to underwater sounds, which differ strongly from AudioSet. LoRA trains about 1% of the weights, so adaptation fits my hardware and the adapter is only a few MB. Without PEFT I would have to fall back to full fine-tuning on a rented GPU or accept a frozen model.

## Evaluation plan

- Test set: the held-out Watkins test split (about 2,300 clips, 44 species), never used for training or model selection. The validation split is used for early stopping and hyperparameters.
- Metrics: accuracy and macro-F1 (macro-F1 matters because many species are rare), plus the number of trainable parameters per model.
- Baselines: EfficientNet-B0 on mel spectrograms (a standard CNN approach) and a frozen AST with a linear head (ablation showing what LoRA adds).
- Latency: median and p95 inference time per clip on my laptop GPU and on CPU. Cost: all local and free, and I report training time per model.
- Limitation: because Watkins clips are clean and always contain an animal, test scores will overestimate performance on real recordings. I will state this in the results, and the optional noise test above measures how large the gap is.
- Failure analysis: at least three concrete misclassifications from the confusion matrix (for example acoustically similar dolphin species). I also check whether resampling to 16 kHz hurts species whose calls lie above 8 kHz, while the EfficientNet baseline uses 44.1 kHz audio.
